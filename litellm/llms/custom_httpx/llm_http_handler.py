import asyncio
import copy
import inspect
import json
import ssl
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager
from functools import lru_cache, partial, reduce
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NamedTuple,
    Optional,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    Union,
    cast,
    get_type_hints,
    overload,
    runtime_checkable,
)
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import httpx
import openai
from h2.events import ConnectionTerminated
from httpx import USE_CLIENT_DEFAULT
from httpx._types import FileContent
from openai.types.file_deleted import FileDeleted
from pydantic import TypeAdapter
from typing_extensions import ReadOnly

import litellm
import litellm.litellm_core_utils
import litellm.types
import litellm.types.utils
from litellm._internal_context import internal_sub_call
from litellm._logging import redact_aws_sigv4_echoes, redact_string, verbose_logger
from litellm.anthropic_beta_headers_manager import (
    aload_beta_headers_config,
    update_headers_with_filtered_beta,
)
from litellm.constants import MAX_FILE_LIST_LIMIT, REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES
from litellm.exceptions import with_provider_reply
from litellm.files.types import FileContentStreamingResult
from litellm.images.fan_out import (
    billed_answers,
    outcomes_of,
    partition_outcomes,
    record_partial_image_spend,
    run_concurrently,
    settle_image_answers,
    split_outcomes,
)
from litellm.images.retries import async_retried, retried
from litellm.images.streaming import (
    AsyncImageStream,
    ImageStream,
    aimage_events_from_sse,
    image_events_from_sse,
    image_stream_requested,
    is_event_stream,
)
from litellm.integrations.custom_logger_v2.enums import Hook
from litellm.integrations.custom_logger_v2.legacy import Admit, hook_subscribers
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2
from litellm.litellm_core_utils.agentic_followup_kwargs import build_agentic_followup_kwargs
from litellm.litellm_core_utils.agentic_loop_refusal import (
    called_tool_names,
    every_claimed_tool_call,
    finalize_refused_responses_turn,
    is_refused_item,
    refused_tool_call_identifiers,
)
from litellm.litellm_core_utils.agentic_loop_settings import (
    DEFAULT_MAX_AGENTIC_LOOPS,
    validated_max_agentic_loops,
)
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.litellm_core_utils.audio_utils.subtitle_utils import (
    SUBTITLE_RESPONSE_FORMATS,
    synthesize_subtitle_document,
)
from litellm.litellm_core_utils.audio_utils.transcription_streaming import litellm_exception_mapper
from litellm.litellm_core_utils.chat_completion_agentic_loop import (
    bill_first_round_on_failure,
    billed_responses_follow_up,
    holds_a_call_the_choice_excludes,
    replay_billed_for_every_round,
    run_chat_completion_agentic_hooks,
    runs_its_own_chat_completion_loop,
    with_caller_tool_choice,
)
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    attribute_or_none,
    callable_of,
    float_of,
    iter_items,
    require_attributes,
    set_provider_response_headers_in_hidden_params,
    str_param,
)
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_value
from litellm.litellm_core_utils.get_litellm_params import AWS_CREDENTIAL_KWARGS_KEYS
from litellm.litellm_core_utils.get_llm_provider_logic import get_provider_affinity_header
from litellm.litellm_core_utils.internal_call_metadata import without_logging_record_ids_in_call_kwargs
from litellm.litellm_core_utils.llm_request_utils import serialize_multipart_form_fields
from litellm.litellm_core_utils.logging_utils import count_follow_up_provider_time
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    rejects_encrypted_reasoning,
    warn_resending_without_rejected_reasoning,
)
from litellm.litellm_core_utils.provider_affinity import (
    ANTHROPIC_MESSAGES_PROTOCOL_HEADERS,
    add_provider_affinity_header,
)
from litellm.litellm_core_utils.realtime_errors import (
    close_after_upstream_handshake_refusal,
    realtime_error_event,
    websocket_close_reason,
)
from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming
from litellm.litellm_core_utils.recovered_provider_errors import (
    build_recovered_provider_error,
    build_recovered_provider_error_from_exception,
    copy_request_for_retry,
    log_recovered_provider_error_retry,
    record_recovered_provider_errors_safely,
    snapshot_original_request_before_retry,
)
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.anthropic.common_utils import merge_anthropic_beta_headers
from litellm.llms.anthropic.messages.utils import current_messages_key_hash_stamp
from litellm.llms.base_llm.anthropic_messages.transformation import (
    BaseAnthropicMessagesConfig,
)
from litellm.llms.base_llm.audio_transcription.transformation import (
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.base_model_iterator import (
    BaseModelResponseIterator,
    MockResponseIterator,
)
from litellm.llms.base_llm.batches.transformation import (
    UNCANCELLABLE_BATCH_STATUSES,
    BaseBatchesCancelConfig,
    BaseBatchesConfig,
    BatchCancelRequest,
    BatchHttpRequest,
)
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.llms.base_llm.containers.transformation import BaseContainerConfig
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.llms.base_llm.evals.transformation import BaseEvalsAPIConfig
from litellm.llms.base_llm.extraction.transformation import BaseExtractionConfig
from litellm.llms.base_llm.files.transformation import (
    BaseFilesConfig,
    BaseFileUploadStream,
)
from litellm.llms.base_llm.google_genai.transformation import (
    BaseGoogleGenAIGenerateContentConfig,
)
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)
from litellm.llms.base_llm.realtime.http_transformation import BaseRealtimeHTTPConfig
from litellm.llms.base_llm.realtime.transformation import BaseRealtimeConfig
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse
from litellm.llms.base_llm.skills.transformation import BaseSkillsAPIConfig
from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig
from litellm.llms.base_llm.vector_store.transformation import (
    BaseDirectVectorStoreConfig,
    BaseQueryEmbeddingVectorStoreConfig,
    BaseVectorStoreConfig,
    EmbedOnceExecutor,
    VectorStoreEmbeddingExecutor,
)
from litellm.llms.base_llm.vector_store_files.transformation import (
    BaseVectorStoreFilesConfig,
)
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.llms.bedrock.base_aws_llm import SignsRequestsWithAWS, run_aws_signing, run_off_loop_if_aws
from litellm.llms.custom_httpx.container_handler import raise_for_error_status
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    anchor_handler_to,
    get_async_httpx_client,
    get_httpx_client,
    header_value,
)
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.llms.custom_httpx.stream_close import aiter_bytes_then_close
from litellm.llms.openai.common_utils import read_create_answer
from litellm.responses.streaming_iterator import (
    BaseResponsesAPIStreamingIterator,
    MockResponsesAPIStreamingIterator,
    ProjectQuotaCallback,
    ResponsesAPIStreamingIterator,
    ResponsesWebSocketStreaming,
    SyncResponsesAPIStreamingIterator,
    TokenLimitCallback,
    responses_ws_token_limits,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.containers.main import (
    ContainerFileListResponse,
    ContainerListResponse,
    ContainerObject,
    DeleteContainerResult,
)
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse
from litellm.types.extraction import ExtractionResponse
from litellm.types.files import StreamingMediaUploadConfig, TwoStepFileUploadConfig, TwoStepFileUploadRequest
from litellm.types.integrations.custom_logger import (
    NON_CODE_INTERPRETER_INTERCEPTION_INTERNAL_PREFIXES,
    AgenticLoopLimitError,
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
    AgenticLoopSafetyError,
    AgenticLoopToolChoiceError,
    bridged_from_chat_completion,
    converted_stream_requested,
    is_interception_internal_key,
)
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)
from litellm.types.llms.anthropic_skills import (
    DeleteSkillResponse,
    ListSkillsResponse,
    Skill,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    CreateBatchRequest,
    CreateFileRequest,
    FileContentRequest,
    HttpxBinaryResponseContent,
    OpenAIFileObject,
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
)
from litellm.types.realtime import RealtimeQueryParams
from litellm.types.rerank import RerankResponse
from litellm.types.responses.main import DeleteResponseResult
from litellm.types.responses.streaming_websocket import ResponsesWebSocketRequestDefaults
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    AgenticLoopParams,
    CallTypes,
    EmbeddingResponse,
    FileTypes,
    LiteLLMBatch,
    StandardLoggingRecoveredProviderError,
    TranscriptionResponse,
)
from litellm.types.vector_store_files import (
    VectorStoreFileContentResponse,
    VectorStoreFileCreateRequest,
    VectorStoreFileDeleteResponse,
    VectorStoreFileListQueryParams,
    VectorStoreFileListResponse,
    VectorStoreFileObject,
    VectorStoreFileUpdateRequest,
)
from litellm.types.vector_stores import (
    VectorStoreCreateOptionalRequestParams,
    VectorStoreCreateResponse,
    VectorStoreSearchOptionalRequestParams,
    VectorStoreSearchResponse,
)
from litellm.types.videos.main import VideoObject
from litellm.utils import (
    CustomStreamWrapper,
    ImageResponse,
    ModelResponse,
    ProviderConfigManager,
    async_pre_call_deployment_hook,
)


def _merge_headers_case_insensitive(
    headers: Mapping[str, object], extra_headers: Mapping[str, object] | None
) -> dict[str, object]:  # mutable-ok: legacy HTTP handler methods require a dict of headers
    overrides: Final = MappingProxyType({name.lower(): (name, value) for name, value in (extra_headers or {}).items()})
    return {
        **{name: value for name, value in headers.items() if name.lower() not in overrides},
        **dict(overrides.values()),
    }


def _client_request_headers(
    response_api_optional_request_params: Mapping[str, object],
    extra_headers: Mapping[str, object] | None,
) -> dict[str, object]:  # mutable-ok: provider validate_environment methods require a dict
    from litellm.litellm_core_utils.core_helpers import as_str_mapping

    optional_headers: Final = as_str_mapping(response_api_optional_request_params.get("extra_headers"))
    return _merge_headers_case_insensitive(
        {name: str(value) for name, value in (optional_headers or {}).items()},
        {name: str(value) for name, value in (extra_headers or {}).items()},
    )


def _stored_response_request_headers(
    responses_api_provider_config: BaseResponsesAPIConfig,
    extra_headers: Mapping[str, object] | None,
    model: str,
    litellm_params: GenericLiteLLMParams,
) -> dict[str, object]:  # mutable-ok: legacy HTTP handler methods require a dict of headers
    provider_headers: Final[Mapping[str, object]] = responses_api_provider_config.validate_environment(
        headers=dict(extra_headers or {}), model=model, litellm_params=litellm_params
    )
    validated_by_provider: Final = responses_api_provider_config.custom_llm_provider == litellm.LlmProviders.CHATGPT
    return responses_api_provider_config.pin_provider_owned_headers(
        _merge_headers_case_insensitive(provider_headers, None if validated_by_provider else extra_headers),
        litellm_params,
    )


def _stored_response_signed_headers(
    responses_api_provider_config: BaseResponsesAPIConfig,
    method: str,
    url: str,
    headers: dict[str, object],  # mutable-ok: legacy HTTP handler methods require a dict of headers
    litellm_params: GenericLiteLLMParams,
    query: Mapping[str, object] | None = None,
    json_body: Mapping[str, object] | None = None,
) -> dict[str, object]:  # mutable-ok: legacy HTTP handler methods require a dict of headers
    query_params: Final = httpx.QueryParams(query)  # pyright: ignore[reportArgumentType]  # httpx handles a non-primitive value itself
    return responses_api_provider_config.sign_stored_response_request(
        method=method,
        url=str(httpx.URL(url).copy_merge_params(query_params)) if query else url,
        headers=headers,
        litellm_params=litellm_params,
        body=httpx.Request(method, url, json=json_body).content if json_body is not None else b"",
    )


def _requested_stream(response_api_optional_request_params: Mapping[str, object]) -> object:
    return response_api_optional_request_params.get("stream", False)


def _record_rejected_reasoning_recovery(
    logging_obj: "LiteLLMLoggingObj | None",
    error: BaseLLMException,
    *,
    model: str,
) -> None:
    existing: Final = tuple(logging_obj.recovered_provider_errors or ()) if logging_obj is not None else ()
    attempt: Final = len(existing) + 1
    verbose_logger.warning(
        "Responses API: retrying after a recoverable HTTP error (status=%s, trigger=%s, model=%s, attempt=%s).",
        error.status_code,
        "rejected_encrypted_reasoning_strip",
        model,
        attempt,
    )
    if logging_obj is not None:
        entry: Final = StandardLoggingRecoveredProviderError(
            attempt=attempt,
            status_code=error.status_code,
            trigger="rejected_encrypted_reasoning_strip",
            error_type=None,
            error_message=redact_string(error.message)[:1000],
        )
        logging_obj.record_recovered_provider_errors((*existing, entry))


def _input_without_rejected_reasoning(
    request_input: str | ResponseInputParam, error: BaseLLMException, custom_llm_provider: str, model: str
) -> ResponseInputParam | None:
    """The input to resend once without the encrypted reasoning the backend refused, else ``None``."""
    if isinstance(request_input, str) or error.status_code != 400:
        return None
    if not rejects_encrypted_reasoning(None, None, error.message):
        return None
    stripped: Final = list(request_input)
    ResponsesAPIRequestUtils.strip_encrypted_reasoning_from_input(stripped)
    if stripped == list(request_input):
        return None
    warn_resending_without_rejected_reasoning(
        provider=custom_llm_provider,
        model=model,
        status_code=error.status_code,
        code=None,
        body=None,
        text=error.message,
    )
    return stripped


def _rust_responses_websocket_enabled(
    custom_llm_provider: str | None,
) -> bool:
    from litellm.rust_bridge.catalog import Route, RouteContext, decision
    from litellm.rust_bridge.configuration import Decision

    context: Final = RouteContext(Route.RESPONSES, provider=custom_llm_provider)
    return decision(context) is not Decision.PYTHON


from .http_handler import realtime_ssl_for_url

if TYPE_CHECKING:
    from aiohttp import ClientSession
    from websockets.asyncio.client import ClientConnection

    from litellm.google_genai.streaming_iterator import (
        AsyncGoogleGenAIGenerateContentStreamingIterator,
        GoogleGenAIGenerateContentStreamingIterator,
    )
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
        FakeAnthropicMessagesStreamIterator,
    )
    from litellm.llms.base_llm.passthrough.transformation import BasePassthroughConfig
    from litellm.responses.streaming_iterator import (
        ResponsesWsFrameGuard,
        ResponsesWsModelCheck,
        ResponsesWsTurnAdmission,
        ResponsesWsTurnUsageRecorder,
    )
    from litellm.types.google_genai.main import GenerateContentResponse
    from litellm.types.llms.openai_evals import (
        CancelEvalResponse,
        CancelRunResponse,
        DeleteEvalResponse,
        Eval,
        ListEvalsResponse,
        ListRunsResponse,
        Run,
        RunDeleteResponse,
    )
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

    LiteLLMLoggingObj = _LiteLLMLoggingObj
    _GenerateContentHandlerResult: TypeAlias = (
        GenerateContentResponse
        | GoogleGenAIGenerateContentStreamingIterator
        | Coroutine[object, object, AsyncGoogleGenAIGenerateContentStreamingIterator | GenerateContentResponse]
    )
else:
    LiteLLMLoggingObj = Any


class _HttpMethodName(Protocol):
    def lower(self) -> str: ...


class _SyncHttpVerbs(Protocol):
    @property
    def get(self) -> Callable[..., httpx.Response]: ...

    @property
    def post(self) -> Callable[..., httpx.Response]: ...

    @property
    def put(self) -> Callable[..., httpx.Response]: ...

    @property
    def patch(self) -> Callable[..., httpx.Response]: ...

    @property
    def delete(self) -> Callable[..., httpx.Response]: ...


class _AsyncHttpVerbs(Protocol):
    @property
    def get(self) -> Callable[..., Awaitable[httpx.Response]]: ...

    @property
    def post(self) -> Callable[..., Awaitable[httpx.Response]]: ...

    @property
    def put(self) -> Callable[..., Awaitable[httpx.Response]]: ...

    @property
    def patch(self) -> Callable[..., Awaitable[httpx.Response]]: ...

    @property
    def delete(self) -> Callable[..., Awaitable[httpx.Response]]: ...


class _VerbRequest(NamedTuple):
    method: str
    keywords: Mapping[str, object]


def _request_method(method: object) -> str:
    return require_attributes(method, _HttpMethodName, "lower").lower()


def _retrieve_request(request: Mapping[str, object]) -> _VerbRequest:
    method: Final = _request_method(request["method"])
    location: Final = {"url": request["url"], "headers": request["headers"]}
    if method != "get" and request.get("data") is not None:
        return _VerbRequest(method=method, keywords={**location, "data": request["data"]})
    return _VerbRequest(method=method, keywords=location)


def _client_attribute(client: object, name: str) -> object:
    return getattr(client, name)  # pyright: ignore[reportAny]  # main looked the verb up with getattr


class _UnlistedVerb(NamedTuple):
    attribute: object


def _sync_http_verb(client: _SyncHttpVerbs, method: str) -> Callable[..., httpx.Response] | _UnlistedVerb:
    match method:
        case "get":
            return client.get
        case "post":
            return client.post
        case "put":
            return client.put
        case "patch":
            return client.patch
        case "delete":
            return client.delete
        case _:
            return _UnlistedVerb(attribute=_client_attribute(client, method))


def _async_http_verb(client: _AsyncHttpVerbs, method: str) -> Callable[..., Awaitable[httpx.Response]] | _UnlistedVerb:
    match method:
        case "get":
            return client.get
        case "post":
            return client.post
        case "put":
            return client.put
        case "patch":
            return client.patch
        case "delete":
            return client.delete
        case _:
            return _UnlistedVerb(attribute=_client_attribute(client, method))


def _call_sync_verb(
    verb: Callable[..., httpx.Response] | _UnlistedVerb, keywords: Mapping[str, object]
) -> httpx.Response:
    if not isinstance(verb, _UnlistedVerb):
        return verb(**keywords)
    return callable_of(verb.attribute)(**keywords)  # pyright: ignore[reportReturnType]  # main returned it as is


async def _call_async_verb(
    verb: Callable[..., Awaitable[httpx.Response]] | _UnlistedVerb, keywords: Mapping[str, object]
) -> httpx.Response:
    if not isinstance(verb, _UnlistedVerb):
        return await verb(**keywords)
    pending: Final = callable_of(verb.attribute)(**keywords)
    return await pending  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # main awaited it as is


def _send_sync_upload(
    client: _SyncHttpVerbs, request: Mapping[str, object], url: object, timeout: float | httpx.Timeout | None
) -> httpx.Response:
    verb: Final = _sync_http_verb(client, _request_method(request.get("method", "POST")))
    return _call_sync_verb(
        verb, {"url": url, "headers": request["headers"], "data": request["data"], "timeout": timeout}
    )


async def _send_async_upload(
    client: _AsyncHttpVerbs, request: Mapping[str, object], url: object, timeout: float | httpx.Timeout | None
) -> httpx.Response:
    verb: Final = _async_http_verb(client, _request_method(request.get("method", "POST")))
    return await _call_async_verb(
        verb, {"url": url, "headers": request["headers"], "data": request["data"], "timeout": timeout}
    )


def _send_sync_presigned(
    client: _SyncHttpVerbs, request: Mapping[str, object], timeout: float | httpx.Timeout | None
) -> httpx.Response:
    verb: Final = _sync_http_verb(client, _request_method(request["method"]))
    return _call_sync_verb(
        verb, {"url": request["url"], "headers": request["headers"], "data": request["data"], "timeout": timeout}
    )


async def _send_async_presigned(
    client: _AsyncHttpVerbs, request: Mapping[str, object], timeout: float | httpx.Timeout | None
) -> httpx.Response:
    verb: Final = _async_http_verb(client, _request_method(request["method"]))
    return await _call_async_verb(
        verb, {"url": request["url"], "headers": request["headers"], "data": request["data"], "timeout": timeout}
    )


def _send_sync_retrieve(client: _SyncHttpVerbs, request: Mapping[str, object]) -> httpx.Response:
    retrieve: Final = _retrieve_request(request)
    return _call_sync_verb(_sync_http_verb(client, retrieve.method), retrieve.keywords)


async def _send_async_retrieve(client: _AsyncHttpVerbs, request: Mapping[str, object]) -> httpx.Response:
    retrieve: Final = _retrieve_request(request)
    return await _call_async_verb(_async_http_verb(client, retrieve.method), retrieve.keywords)


class _HeaderItems(Protocol):
    def items(self) -> Iterable[tuple[str, object]]: ...


class _RealtimeClientWebSocket(Protocol):
    async def send_text(self, data: str) -> None: ...

    async def close(self, code: int = ..., reason: str | None = ...) -> None: ...


class _ResponsesClientWebSocket(Protocol):
    async def send_text(self, data: str) -> None: ...

    async def receive_text(self) -> str: ...

    async def close(self, code: int = ..., reason: str | None = ...) -> None: ...


class _WebsocketsExceptions(Protocol):
    @property
    def WebSocketException(self) -> type[Exception]: ...


class _WebsocketsModule(Protocol):
    @property
    def exceptions(self) -> _WebsocketsExceptions: ...

    def connect(
        self,
        uri: str,
        *,
        additional_headers: Mapping[str, str],
        max_size: int | None,
        ssl: bool | str | ssl.SSLContext | None,
        open_timeout: float,
    ) -> Awaitable["ClientConnection"]: ...


_ResponseT = TypeVar("_ResponseT")
_IMAGE_EDIT_CHUNK_SIZE: Final = 1024 * 1024


def _image_edit_chunks(body: str) -> Iterator[bytes]:
    for start in range(0, len(body), _IMAGE_EDIT_CHUNK_SIZE):
        yield body[start : start + _IMAGE_EDIT_CHUNK_SIZE].encode("ascii")


class _ImageEditContent:
    def __init__(self, body: str) -> None:
        self._body = body

    def __iter__(self) -> Iterator[bytes]:
        return _image_edit_chunks(self._body)


class _AsyncImageEditContent:
    def __init__(self, body: str) -> None:
        self._body = body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in _image_edit_chunks(self._body):
            yield chunk


def _ascii_image_edit_stream_body(data: object, files: object) -> str | None:
    if isinstance(data, str) and data.isascii() and not files:
        return data
    return None


def _image_edit_stream_headers(
    headers: Mapping[str, object], body: str
) -> dict[str, object]:  # mutable-ok: HTTPHandler.post and AsyncHTTPHandler.post require dict headers
    return {
        **{key: value for key, value in headers.items() if key.lower() not in ("content-length", "transfer-encoding")},
        "Content-Length": str(len(body)),
    }


class _DeleteRequestKwargs(TypedDict, total=False):
    url: ReadOnly[str]
    headers: ReadOnly[dict[str, object]]
    timeout: ReadOnly[float | httpx.Timeout | None]
    json: dict[str, object]


class _MediaUploadKwargs(TypedDict, total=False):
    headers: dict[str, str]
    content: Iterator[bytes] | AsyncIterator[bytes]
    timeout: float | httpx.Timeout


@runtime_checkable
class _AsyncFilesEnvironmentValidator(Protocol):
    async def avalidate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: mirrors the sync validate_environment contract this overrides
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: mirrors the sync validate_environment contract this overrides
        optional_params: dict[str, object],  # mutable-ok: mirrors the sync validate_environment contract this overrides
        litellm_params: dict[str, object],  # mutable-ok: mirrors the sync validate_environment contract this overrides
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]: ...  # mutable-ok: mirrors the sync validate_environment contract this overrides


async def _avalidate_files_environment(
    provider_config: BaseFilesConfig | BaseBatchesConfig,
    *,
    headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
    model: str,
    messages: list[AllMessageValues],  # mutable-ok: mirrors the sync validate_environment contract this overrides
    optional_params: dict[str, object],  # mutable-ok: mirrors the sync validate_environment contract this overrides
    litellm_params: dict[str, object],  # mutable-ok: mirrors the sync validate_environment contract this overrides
    api_key: str | None,
) -> dict:  # mutable-ok: mirrors the sync validate_environment contract this overrides
    """Await the provider's async credential hook when it has one (e.g. Anthropic's workload
    identity token exchange); otherwise offload the sync hook to a worker thread. Either way
    the caller, an async file handler, never blocks the event loop on it."""
    if isinstance(provider_config, _AsyncFilesEnvironmentValidator) and inspect.iscoroutinefunction(
        provider_config.avalidate_environment
    ):
        return await provider_config.avalidate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
        )
    return await asyncio.to_thread(
        provider_config.validate_environment,
        headers=headers,
        model=model,
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        api_key=api_key,
    )


class _SignedBodyKwargs(TypedDict, total=False):
    data: ReadOnly[bytes]
    json: ReadOnly[dict[str, object]]


class _AgenticLoopParamsView(TypedDict):
    agentic_loop_params: ReadOnly[AgenticLoopParams]


_GOAWAY_RETRY_MESSAGE: Final = "Vector store search connection was closed by an HTTP/2 GOAWAY, retrying once"


def _closed_by_http2_goaway(error: httpx.RemoteProtocolError) -> bool:
    cause: Final = error.__cause__
    if cause is None:
        return False
    cause_args: Final[tuple[object, ...]] = cause.args
    return any(isinstance(arg, ConnectionTerminated) for arg in cause_args)


async def _asend_with_goaway_retry(send: Callable[[], Awaitable[httpx.Response]]) -> httpx.Response:
    try:
        return await send()
    except httpx.RemoteProtocolError as error:
        if not _closed_by_http2_goaway(error):
            raise
        verbose_logger.warning(_GOAWAY_RETRY_MESSAGE)
        return await send()


def _send_with_goaway_retry(send: Callable[[], httpx.Response]) -> httpx.Response:
    try:
        return send()
    except httpx.RemoteProtocolError as error:
        if not _closed_by_http2_goaway(error):
            raise
        verbose_logger.warning(_GOAWAY_RETRY_MESSAGE)
        return send()


def _vector_store_search_timeout(provider_config: BaseVectorStoreConfig) -> BaseLLMException:
    return provider_config.get_error_class(
        error_message="Vector store search exceeded the caller timeout.", status_code=408, headers=httpx.Headers()
    )


_Sent = TypeVar("_Sent")
_FOLLOW_UP_SEARCH_ERRORS: Final = (httpx.HTTPStatusError, BaseLLMException, openai.APIError)


def _less(seconds: float | None, elapsed: float) -> float | None:
    return None if seconds is None else seconds - elapsed


def _seconds(timeout: object) -> float | None:
    if isinstance(timeout, (int, float)):
        return float(timeout)
    if not isinstance(timeout, str):
        return None
    try:
        return float(timeout)
    except ValueError:
        return None


def _time_left(timeout: float | httpx.Timeout | None, elapsed: float) -> float | httpx.Timeout | None:
    seconds: Final = _seconds(timeout)
    if seconds is not None:
        return seconds - elapsed
    if isinstance(timeout, httpx.Timeout):
        return httpx.Timeout(
            connect=timeout.connect,
            read=_less(timeout.read, elapsed),
            write=_less(timeout.write, elapsed),
            pool=timeout.pool,
        )
    return timeout


def _time_spent(left: float | httpx.Timeout | None) -> bool:
    phases: Final = (left.read, left.write) if isinstance(left, httpx.Timeout) else (left,)
    return any(isinstance(seconds, (int, float)) and seconds <= 0 for seconds in phases)


def _follow_up_send(
    send: Callable[[VectorStoreSearchOptionalRequestParams, float | httpx.Timeout | None], _Sent],
    timeout: float | httpx.Timeout | None,
    started: float,
) -> Callable[[VectorStoreSearchOptionalRequestParams], _Sent] | None:
    left: Final = _time_left(timeout, time.monotonic() - started)
    if _time_spent(left):
        return None
    return lambda params: send(params, left)


def _search_page(
    provider_config: BaseVectorStoreConfig, response: httpx.Response, logging_obj: LiteLLMLoggingObj
) -> VectorStoreSearchResponse:
    return provider_config.transform_search_vector_store_response(response=response, litellm_logging_obj=logging_obj)


def _fewer_hits(follow_up: VectorStoreSearchResponse, page: VectorStoreSearchResponse) -> bool:
    return len(follow_up.get("data") or []) < len(page.get("data") or [])


def _at_most(page: VectorStoreSearchResponse, keep: int) -> VectorStoreSearchResponse:
    hits: Final = page.get("data") or []
    return {**page, "data": hits[:keep]}


def _search_with_follow_up(
    provider_config: BaseVectorStoreConfig,
    send: Callable[[VectorStoreSearchOptionalRequestParams], httpx.Response] | None,
    sent: VectorStoreSearchOptionalRequestParams,
    response: httpx.Response,
    logging_obj: LiteLLMLoggingObj,
) -> VectorStoreSearchResponse:
    page: Final = _search_page(provider_config, response, logging_obj)
    if send is None:
        return page
    again: Final = provider_config.search_again(response, page, sent)
    if again is None:
        return page
    try:
        with logging_obj.preserving_original_request_for_retry():
            follow_up_response: Final = send(again.params)
            follow_up: Final = _search_page(provider_config, follow_up_response, logging_obj)
    except _FOLLOW_UP_SEARCH_ERRORS as error:
        verbose_logger.warning("Vector store search kept its first page after its follow-up search failed: %s", error)
        return page
    logging_obj.record_recovered_provider_errors(())
    if _fewer_hits(follow_up, page):
        return page
    again.answered()
    return _at_most(follow_up, again.keep)


async def _asearch_with_follow_up(
    provider_config: BaseVectorStoreConfig,
    send: Callable[[VectorStoreSearchOptionalRequestParams], Awaitable[httpx.Response]] | None,
    sent: VectorStoreSearchOptionalRequestParams,
    response: httpx.Response,
    logging_obj: LiteLLMLoggingObj,
) -> VectorStoreSearchResponse:
    page: Final = _search_page(provider_config, response, logging_obj)
    if send is None:
        return page
    again: Final = provider_config.search_again(response, page, sent)
    if again is None:
        return page
    try:
        with logging_obj.preserving_original_request_for_retry():
            follow_up_response: Final = await send(again.params)
            follow_up: Final = _search_page(provider_config, follow_up_response, logging_obj)
    except _FOLLOW_UP_SEARCH_ERRORS as error:
        verbose_logger.warning("Vector store search kept its first page after its follow-up search failed: %s", error)
        return page
    logging_obj.record_recovered_provider_errors(())
    if _fewer_hits(follow_up, page):
        return page
    again.answered()
    return _at_most(follow_up, again.keep)


def _is_sized_json_body(response: httpx.Response) -> bool:
    headers: Final = httpx.Headers(response.headers)
    media_types: Final = (value.split(";")[0].strip().lower() for value in headers.get_list("content-type"))
    return "content-length" in headers and "application/json" in media_types


def _is_json_document(content: bytes) -> bool:
    try:
        return isinstance(json.loads(content), dict)
    except ValueError:
        return False


def _signed_body_kwargs(*, signed_body: bytes | None, data: dict[str, object]) -> _SignedBodyKwargs:
    if signed_body is not None:
        return {"data": signed_body}
    return {"json": data}


def _response_content_type(headers: Mapping[str, str]) -> str:
    return headers.get("content-type", "")


def _answered_json(response: httpx.Response) -> bool:
    return "application/json" in _response_content_type(response.headers).lower()


def _stream_query_params(stream: bool, starting_after: int | None) -> Mapping[str, object]:
    if not stream:
        return {}
    if starting_after is None:
        return {"stream": "true"}
    return {"stream": "true", "starting_after": starting_after}


def _google_genai_streaming_hidden_params(
    *,
    api_base: str,
    litellm_params: GenericLiteLLMParams,
    logging_obj: LiteLLMLoggingObj,
    response_headers: httpx.Headers,
) -> dict[str, object]:
    """Pre-stream metadata for proxy response headers (mirrors CustomStreamWrapper._hidden_params)."""
    from litellm.litellm_core_utils.core_helpers import process_response_headers

    _model_info: Final[Mapping[str, object]] = dict(getattr(litellm_params, "model_info", None) or {})
    _raw_id: Final = _model_info.get("id") or logging_obj.get_router_model_id() or ""
    _model_id: Final = _raw_id if isinstance(_raw_id, str) else str(_raw_id)
    return {
        "model_id": _model_id,
        "api_base": api_base,
        "cache_key": "",
        "response_cost": "",
        "additional_headers": process_response_headers(response_headers),
    }


def _log_generate_content_request(
    logging_obj: LiteLLMLoggingObj,
    contents: object,
    api_base: str,
    headers: Mapping[str, object],
    body: Mapping[str, object],
) -> None:
    logging_obj.pre_call(
        input=contents,
        api_key="",
        additional_args={"complete_input_dict": body, "api_base": api_base, "headers": headers},
    )


@lru_cache(maxsize=None)
def _responses_api_optional_request_param_names() -> frozenset[str]:
    return frozenset(get_type_hints(ResponsesAPIOptionalRequestParams).keys())


def _custom_logger_callbacks(logging_obj: LiteLLMLoggingObj) -> list["CustomLogger"]:
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import (
        get_custom_logger_compatible_class,
    )

    dynamic_success_callbacks: Final = getattr(logging_obj, "dynamic_success_callbacks", None)
    callbacks: Final = list(litellm.callbacks)
    if isinstance(dynamic_success_callbacks, (list, tuple)):
        callbacks.extend(dynamic_success_callbacks)

    custom_loggers: Final[list[CustomLogger]] = []
    for cb in callbacks:
        if isinstance(cb, str):
            resolved = get_custom_logger_compatible_class(cb)
            if resolved is None:
                continue
            cb = resolved
        if isinstance(cb, CustomLogger):
            custom_loggers.append(cb)
    return custom_loggers


def _has_pre_call_deployment_hook(logging_obj: LiteLLMLoggingObj) -> bool:
    from litellm.integrations.custom_logger import CustomLogger

    base_func: Final = CustomLogger.async_pre_call_deployment_hook
    for cb in _custom_logger_callbacks(logging_obj):
        cb_func = getattr(type(cb), "async_pre_call_deployment_hook", base_func)
        if getattr(cb_func, "__func__", cb_func) is not getattr(base_func, "__func__", base_func):
            return True
    return False


def _run_responses_deployment_hook(
    *,
    model: str,
    request_input: str | ResponseInputParam,
    custom_llm_provider: str,
    optional_params: Mapping[str, object],
    litellm_params: GenericLiteLLMParams,
) -> Mapping[str, object]:
    return run_async_function(
        async_pre_call_deployment_hook,
        {
            **dict(litellm_params),
            **optional_params,
            "model": model,
            "input": request_input,
            "custom_llm_provider": custom_llm_provider,
        },
        CallTypes.responses.value,
        include_v2=True,
    )


def _has_v2_deployment_hook() -> bool:
    return (
        Hook.pre_deployment_call in CustomLoggerV2.declared_hooks
        and hook_subscribers(Hook.pre_deployment_call, litellm.callbacks, admit=Admit.every_logger).has_v2
    )


def _bridged_chat_request_fields(data: Mapping[str, object], logging_obj: LiteLLMLoggingObj) -> Mapping[str, object]:
    from litellm.litellm_core_utils.litellm_logging import BridgedChatRequest

    if not isinstance(getattr(logging_obj, "bridged_chat_request", None), BridgedChatRequest):
        return MappingProxyType({})
    from litellm.completion_extras.litellm_responses_transformation.transformation import bounded_call_id_fields

    return bounded_call_id_fields(data)


def _stamped_messages_responses_identity(
    responses_api_provider_config: BaseResponsesAPIConfig,
    model: str,
    data: Mapping[str, object],
) -> Mapping[str, object]:
    stamp: Final = current_messages_key_hash_stamp()
    if stamp is None:
        return MappingProxyType({})
    if "user" not in data and "user" not in responses_api_provider_config.get_supported_openai_params(model):
        return MappingProxyType({})
    return {"user": stamp.key_hash}


def _mask_presigned_request_headers(transformed_request: bytes | str | dict) -> bytes | str | dict[str, object]:
    """A pre-signed request carries its auth inside its own ``headers`` key, which
    logging treats as request body (only the top-level headers channel gets masked),
    so mask it here before the request is handed to ``pre_call``."""
    if not isinstance(transformed_request, dict):
        return transformed_request
    request_headers: Final = transformed_request.get("headers")
    if not isinstance(request_headers, dict):
        return transformed_request

    from litellm.litellm_core_utils.litellm_logging import (
        get_masked_values,
    )

    return {
        **transformed_request,
        "headers": get_masked_values(request_headers),
    }


def _log_batch_http_request(logging_obj: "LiteLLMLoggingObj", request: BatchHttpRequest) -> None:
    logging_obj.pre_call(  # pyright: ignore[reportUnknownMemberType]  # Logging.pre_call is untyped
        input="",
        api_key="",
        additional_args={
            "complete_input_dict": _mask_presigned_request_headers({**request, "headers": dict(request["headers"])}),
            "api_base": request["url"],
        },
    )


def _raise_when_uncancellable(batch: LiteLLMBatch, provider_config: BaseBatchesConfig) -> LiteLLMBatch:
    if batch.status in UNCANCELLABLE_BATCH_STATUSES:
        raise provider_config.get_error_class(
            error_message=f"Cannot cancel a batch with status '{batch.status}'.", status_code=409, headers={}
        )
    return batch


def _aws_signing_overrides(
    optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: litellm_params[key]
            for key in (*AWS_CREDENTIAL_KWARGS_KEYS, "metadata", "litellm_metadata")
            if optional_params.get(key) is None and litellm_params.get(key) is not None
        }
    )


class _PreparedFileContentRequest(NamedTuple):
    url: str
    params: dict
    headers: dict


def _logged_file_content_request(
    url: str,
    params: dict[str, object],
    request_headers: dict[str, object],
    file_content_request: "FileContentRequest",
    logging_obj: LiteLLMLoggingObj,
) -> _PreparedFileContentRequest:
    logging_obj.pre_call(
        input="",
        api_key="",
        additional_args={"api_base": url, "headers": request_headers, "file_id": file_content_request.get("file_id")},
    )
    return _PreparedFileContentRequest(url=url, params=params, headers=request_headers)


_DECODED_BODY_STALE_HEADERS: Final[frozenset[str]] = frozenset({"content-encoding", "content-length"})
_OPTIONAL_PARAMS: Final = TypeAdapter(Mapping[str, object])
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_OBJECTS: Final = TypeAdapter(list[dict[str, object]])
_DECODED_JSON: Final = TypeAdapter(object)
_AGENTIC_HOOK_RESULT: Final = TypeAdapter(object)


def _timeout_param(params: Mapping[str, object]) -> float:
    return float_of(params.get("timeout", 0))


def _decoded_body_headers(response: httpx.Response) -> httpx.Headers:
    """
    `aiter_bytes` yields the decoded body, so the upstream transfer headers only
    describe the bytes on the wire when no content-encoding was applied.
    """
    content_encoding: Final = header_value(response.headers, "content-encoding")
    if content_encoding is None or content_encoding.lower() == "identity":
        return response.headers
    return httpx.Headers(
        [
            (name, value)
            for name, value in response.headers.multi_items()
            if name.lower() not in _DECODED_BODY_STALE_HEADERS
        ]
    )


def _ws_callbacks_exposing(method_name: str) -> tuple[object, ...]:
    """Duck-type discover proxy hooks exposing a per-frame check, so the
    Responses WebSocket loop can run it on every ``response.create`` frame,
    not just the connection's first one.

    Uses duck-typing on ``litellm.callbacks`` (rather than importing the
    proxy hook directly) to avoid a layering violation (SDK importing from
    the proxy layer).
    """
    import litellm as _litellm

    callbacks: Final = cast(  # cast-ok: callback registry is inspected before protocol use
        Sequence[object], _litellm.callbacks
    )
    return tuple(callback for callback in callbacks if callable(getattr(callback, method_name, None)))


def _collect_ws_project_quota_callbacks() -> tuple[ProjectQuotaCallback, ...]:
    return tuple(
        cast(ProjectQuotaCallback, callback)  # cast-ok: required callback method is callable
        for callback in _ws_callbacks_exposing("enforce_project_io_token_quota_for_frame")
    )


def _collect_ws_token_limit_callbacks() -> tuple[TokenLimitCallback, ...]:
    return tuple(
        cast(TokenLimitCallback, callback)  # cast-ok: required callback method is callable
        for callback in _ws_callbacks_exposing("enforce_token_limits_for_frame")
    )


def _ws_model_group(litellm_metadata: Mapping[str, object] | None, model: str) -> str:
    model_group: Final = (litellm_metadata or {}).get("model_group")
    return model_group if isinstance(model_group, str) and model_group else model


def _unwrap_provider_error(error: Exception) -> Exception:
    if not isinstance(error, httpx.TransportError):
        return error
    current: BaseException | None = error.__cause__  # rebind-ok: walks the bounded exception cause chain
    for _ in range(10):
        if current is None:
            return error
        if isinstance(current, BaseLLMException):
            return current
        current = current.__cause__
    return error


def _header_items(value: object) -> _HeaderItems | None:
    return require_attributes(value, _HeaderItems, "items") if value else None


def _merge_messages_header_sources(*sources: _HeaderItems | None) -> Mapping[str, object]:
    """Later sources win per header, except ``anthropic-beta``, which unions every source so client betas
    never drop a deployment's configured ones."""
    entries: Final = tuple(chain.from_iterable(() if source is None else source.items() for source in sources))
    beta_values: Final = tuple(
        cast("str | Sequence[str]", value)  # cast-ok: the merge helper skips non-str list entries
        for name, value in entries
        if name.lower() == "anthropic-beta" and isinstance(value, str | Sequence)
    )
    merged_beta: Final = reduce(merge_anthropic_beta_headers, beta_values, "")
    return MappingProxyType(
        {name: value for name, value in entries if name.lower() != "anthropic-beta"}
        | ({"anthropic-beta": merged_beta} if merged_beta else {})
    )


def _async_client_params_dict(ssl_verify: object, keepalive_timeout: object) -> Mapping[str, object]:
    if keepalive_timeout is not None:
        return {"ssl_verify": ssl_verify, "keepalive_timeout": keepalive_timeout}
    return {"ssl_verify": ssl_verify}


def _build_async_client_params(litellm_params: object) -> Mapping[str, object]:
    if isinstance(litellm_params, GenericLiteLLMParams):
        return _async_client_params_dict(
            litellm_params.get("ssl_verify", None),
            litellm_params.get("keepalive_timeout"),
        )
    mapping: Final = as_str_mapping(litellm_params)
    if mapping is None:
        return {"ssl_verify": None}
    return _async_client_params_dict(mapping.get("ssl_verify", None), mapping.get("keepalive_timeout"))


class BaseLLMHTTPHandler:
    async def _make_common_async_call(
        self,
        async_httpx_client: AsyncHTTPHandler,
        provider_config: BaseConfig,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        timeout: float | httpx.Timeout,
        litellm_params: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        stream: bool = False,
        signed_json_body: bytes | None = None,
    ) -> httpx.Response:
        """Common implementation across stream + non-stream calls. Meant to ensure consistent error-handling."""
        max_retry_on_unprocessable_entity_error: Final = provider_config.max_retry_on_unprocessable_entity_error
        max_attempts: Final = max(max_retry_on_unprocessable_entity_error, 1)

        response: httpx.Response | None = None
        request_data = data  # rebind-ok: retry transforms a copy of the request payload
        recovered_records: tuple[StandardLoggingRecoveredProviderError, ...] = ()  # rebind-ok: per-attempt records
        for i in range(max_attempts):
            try:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=(signed_json_body if signed_json_body is not None else json.dumps(request_data)),
                    timeout=timeout,
                    stream=stream,
                    logging_obj=logging_obj,
                )
            except httpx.HTTPStatusError as e:
                hit_max_retry = i + 1 == max_retry_on_unprocessable_entity_error
                should_retry = provider_config.should_retry_llm_api_inside_llm_translation_on_http_error(
                    e=e, litellm_params=litellm_params
                )
                if should_retry and not hit_max_retry and signed_json_body is None:
                    failed_attempt = len(recovered_records) + 1
                    if failed_attempt == 1:
                        snapshot_original_request_before_retry(logging_obj, request_data)
                        request_data = copy_request_for_retry(request_data)
                    if logging_obj.baseline_cache_context is not None:
                        await logging_obj.invalidate_baseline_cache_estimate("retried_request")
                    trigger = provider_config.get_http_error_retry_trigger(e=e)
                    record = build_recovered_provider_error_from_exception(
                        error=e,
                        attempt=failed_attempt,
                        trigger=trigger,
                    )
                    recovered_records = (*recovered_records, record)
                    model_val = request_data.get("model")
                    model_name = model_val if isinstance(model_val, str) else logging_obj.model
                    log_recovered_provider_error_retry(
                        handler_name="HTTP chat handler",
                        status_code=record["status_code"],
                        trigger=trigger,
                        model=model_name,
                        next_attempt=failed_attempt + 1,
                        max_attempts=max_attempts,
                    )
                    request_data = provider_config.transform_request_on_unprocessable_entity_error(
                        e=e, request_data=request_data
                    )
                    record_recovered_provider_errors_safely(
                        logging_obj, recovered_records, retried_request_body=request_data
                    )
                    continue
                else:
                    raise self._handle_error(e=e, provider_config=provider_config)
            except Exception as e:
                raise self._handle_error(e=e, provider_config=provider_config)
            break

        if response is None:
            raise provider_config.get_error_class(
                error_message="No response from the API",
                status_code=422,  # don't retry on this error
                headers={},
            )

        return response

    def _make_common_sync_call(
        self,
        sync_httpx_client: HTTPHandler,
        provider_config: BaseConfig,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        timeout: float | httpx.Timeout,
        litellm_params: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        stream: bool = False,
        signed_json_body: bytes | None = None,
    ) -> httpx.Response:
        max_retry_on_unprocessable_entity_error: Final = provider_config.max_retry_on_unprocessable_entity_error
        max_attempts: Final = max(max_retry_on_unprocessable_entity_error, 1)

        response: httpx.Response | None = None
        request_data = data  # rebind-ok: retry transforms a copy of the request payload
        recovered_records: tuple[StandardLoggingRecoveredProviderError, ...] = ()  # rebind-ok: per-attempt records

        for i in range(max_attempts):
            try:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=(signed_json_body if signed_json_body is not None else json.dumps(request_data)),
                    timeout=timeout,
                    stream=stream,
                    logging_obj=logging_obj,
                )
            except httpx.HTTPStatusError as e:
                hit_max_retry = i + 1 == max_retry_on_unprocessable_entity_error
                should_retry = provider_config.should_retry_llm_api_inside_llm_translation_on_http_error(
                    e=e, litellm_params=litellm_params
                )
                if should_retry and not hit_max_retry and signed_json_body is None:
                    failed_attempt = len(recovered_records) + 1
                    if failed_attempt == 1:
                        snapshot_original_request_before_retry(logging_obj, request_data)
                        request_data = copy_request_for_retry(request_data)
                    trigger = provider_config.get_http_error_retry_trigger(e=e)
                    record = build_recovered_provider_error_from_exception(
                        error=e,
                        attempt=failed_attempt,
                        trigger=trigger,
                    )
                    recovered_records = (*recovered_records, record)
                    model_val = request_data.get("model")
                    model_name = model_val if isinstance(model_val, str) else logging_obj.model
                    log_recovered_provider_error_retry(
                        handler_name="HTTP chat handler",
                        status_code=record["status_code"],
                        trigger=trigger,
                        model=model_name,
                        next_attempt=failed_attempt + 1,
                        max_attempts=max_attempts,
                    )
                    request_data = provider_config.transform_request_on_unprocessable_entity_error(
                        e=e, request_data=request_data
                    )
                    record_recovered_provider_errors_safely(
                        logging_obj, recovered_records, retried_request_body=request_data
                    )
                    continue
                else:
                    raise self._handle_error(e=e, provider_config=provider_config)
            except Exception as e:
                raise self._handle_error(e=e, provider_config=provider_config)
            break

        if response is None:
            raise provider_config.get_error_class(
                error_message="No response from the API",
                status_code=422,  # don't retry on this error
                headers={},
            )

        return response

    async def async_completion(
        self,
        custom_llm_provider: str,
        provider_config: BaseConfig,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        timeout: float | httpx.Timeout,
        model: str,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        messages: list,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        client: AsyncHTTPHandler | None = None,
        json_mode: bool = False,
        signed_json_body: bytes | None = None,
        shared_session: Optional["ClientSession"] = None,
    ):
        if client is None:
            verbose_logger.debug(
                "Creating HTTP client with shared_session: %s", id(shared_session) if shared_session else None
            )
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        response: Final = await self._make_common_async_call(
            async_httpx_client=async_httpx_client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data=data,
            timeout=timeout,
            litellm_params=litellm_params,
            stream=False,
            logging_obj=logging_obj,
            signed_json_body=signed_json_body,
        )
        initial_response: Final = provider_config.transform_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            json_mode=json_mode,
        )

        # Call agentic chat completion hooks
        final_response: Final = await self._call_agentic_chat_completion_hooks(
            response=initial_response,
            model=model,
            messages=messages,
            optional_params=optional_params,
            logging_obj=logging_obj,
            stream=False,
            custom_llm_provider=custom_llm_provider,
            kwargs=litellm_params,
        )

        return final_response if final_response is not None else initial_response

    def completion(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str | None,
        custom_llm_provider: str,
        model_response: ModelResponse,
        encoding: "Tokenizer | None",
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict,
        timeout: float | httpx.Timeout,
        litellm_params: dict[str, object],
        acompletion: bool,
        stream: bool | None = False,
        fake_stream: bool = False,
        api_key: str | None = None,
        headers: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        provider_config: BaseConfig | None = None,
        shared_session: Optional["ClientSession"] = None,
    ):
        json_mode: Final[bool] = optional_params.pop("json_mode", False)
        extra_body: Final = cast(  # cast-ok: optional_params is declared as a bare dict
            "Mapping[str, object] | None", optional_params.pop("extra_body", None)
        )

        provider_config = provider_config or ProviderConfigManager.get_provider_chat_config(
            model=model, provider=litellm.LlmProviders(custom_llm_provider)
        )
        if provider_config is None:
            raise ValueError(f"Provider config not found for model: {model} and provider: {custom_llm_provider}")

        fake_stream = (
            fake_stream
            or optional_params.pop("fake_stream", False) is True
            or provider_config.should_fake_stream(model=model, custom_llm_provider=custom_llm_provider, stream=stream)
        )

        # get config from model, custom llm provider
        request_headers: Final = cast(  # cast-ok: validate_environment is declared as a bare dict
            "dict[str, object]",
            provider_config.validate_environment(
                api_key=api_key,
                headers=headers or {},
                model=model,
                messages=messages,
                optional_params=optional_params,
                api_base=api_base,
                litellm_params=litellm_params,
            ),
        )

        api_base = provider_config.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            stream=False if fake_stream else stream,
            litellm_params=litellm_params,
        )

        if extra_body is not None:
            provider_config.validate_extra_body(
                extra_body=extra_body,
                headers=request_headers,
                optional_params=optional_params,
                litellm_params=litellm_params,
            )

        def sign_and_log(
            transformed: dict[str, object],  # mutable-ok: async_completion takes dict
        ) -> tuple[dict[str, object], dict[str, object], bytes | None]:  # mutable-ok: async_completion takes dict
            data: Final = (
                provider_config.merge_extra_body(
                    extra_body=extra_body, request=transformed, model=model, litellm_params=litellm_params
                )
                if extra_body is not None
                else transformed
            )
            signed: Final = cast(  # cast-ok: sign_request is declared as a bare dict
                "tuple[dict[str, object], bytes | None]",
                provider_config.sign_request(
                    headers=request_headers,
                    optional_params={
                        **optional_params,
                        **_aws_signing_overrides(optional_params, litellm_params),
                    },
                    request_data=data,
                    api_base=api_base,
                    api_key=api_key,
                    stream=stream,
                    fake_stream=fake_stream,
                    model=model,
                ),
            )
            logging_obj.pre_call(
                input=messages,
                api_key=api_key,
                additional_args={
                    "complete_input_dict": data,
                    "api_base": api_base,
                    "headers": signed[0],
                },
            )
            if litellm_params.get("_websearch_interception_converted_stream", False):
                logging_obj.model_call_details["websearch_interception_converted_stream"] = True
            else:
                logging_obj.model_call_details.pop("websearch_interception_converted_stream", None)
            return data, signed[0], signed[1]

        def dispatch_async(
            data: dict[str, object],  # mutable-ok: async_completion takes dict
            signed_headers: dict[str, object],  # mutable-ok: async_completion takes dict
            signed_json_body: bytes | None,
        ) -> Coroutine[object, object, ModelResponse | CustomStreamWrapper]:
            async_client: Final = client if isinstance(client, AsyncHTTPHandler) else None
            if stream is True:
                return self.acompletion_stream_function(
                    model=model,
                    messages=messages,
                    api_base=api_base,
                    headers=signed_headers,
                    custom_llm_provider=custom_llm_provider,
                    provider_config=provider_config,
                    timeout=timeout,
                    logging_obj=logging_obj,
                    data=self._add_stream_param_to_request_body(
                        data=data,
                        provider_config=provider_config,
                        fake_stream=fake_stream,
                    ),
                    fake_stream=fake_stream,
                    client=async_client,
                    litellm_params=litellm_params,
                    json_mode=json_mode,
                    optional_params=optional_params,
                    signed_json_body=signed_json_body,
                )
            return self.async_completion(
                custom_llm_provider=custom_llm_provider,
                provider_config=provider_config,
                api_base=api_base,
                headers=signed_headers,
                data=data,
                timeout=timeout,
                model=model,
                model_response=model_response,
                logging_obj=logging_obj,
                api_key=api_key,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                encoding=encoding,
                client=async_client,
                json_mode=json_mode,
                signed_json_body=signed_json_body,
                shared_session=shared_session,
            )

        if acompletion is True and provider_config.uses_async_transform_request:

            async def transform_then_dispatch() -> ModelResponse | CustomStreamWrapper:
                transformed: Final = cast(  # cast-ok: async_transform_request is declared as a bare dict
                    "dict[str, object]",
                    await provider_config.async_transform_request(
                        model=model,
                        messages=messages,
                        optional_params=optional_params,
                        litellm_params=litellm_params,
                        headers=request_headers,
                    ),
                )
                signed_request: Final = await (
                    run_aws_signing(sign_and_log, transformed)
                    if isinstance(provider_config, SignsRequestsWithAWS)
                    else asyncio.to_thread(sign_and_log, transformed)
                )
                return await dispatch_async(*signed_request)

            return transform_then_dispatch()

        data, signed_headers, signed_json_body = sign_and_log(
            provider_config.transform_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                headers=request_headers,
            )
        )

        if acompletion is True:
            return dispatch_async(data, signed_headers, signed_json_body)

        if stream is True:
            data = self._add_stream_param_to_request_body(
                data=data,
                provider_config=provider_config,
                fake_stream=fake_stream,
            )
            if provider_config.has_custom_stream_wrapper is True and not fake_stream:
                return provider_config.get_sync_custom_stream_wrapper(
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    logging_obj=logging_obj,
                    api_base=api_base,
                    headers=signed_headers,
                    data=data,
                    signed_json_body=signed_json_body,
                    messages=messages,
                    client=client,
                    json_mode=json_mode,
                    litellm_params=litellm_params,
                    timeout=timeout,
                )
            completion_stream, headers = self.make_sync_call(
                provider_config=provider_config,
                api_base=api_base,
                headers=signed_headers,
                data=data,
                signed_json_body=signed_json_body,
                original_data=data,
                model=model,
                messages=messages,
                logging_obj=logging_obj,
                timeout=timeout,
                fake_stream=fake_stream,
                client=(client if client is not None and isinstance(client, HTTPHandler) else None),
                litellm_params=litellm_params,
                json_mode=json_mode,
                optional_params=optional_params,
            )
            return CustomStreamWrapper(
                completion_stream=completion_stream,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                _response_headers=headers,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(
                params={"ssl_verify": litellm_params.get("ssl_verify", None)},
            )
        else:
            sync_httpx_client = client

        response: Final = self._make_common_sync_call(
            sync_httpx_client=sync_httpx_client,
            provider_config=provider_config,
            api_base=api_base,
            headers=signed_headers,
            data=data,
            signed_json_body=signed_json_body,
            timeout=timeout,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
        )
        return provider_config.transform_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            json_mode=json_mode,
        )

    def make_sync_call(
        self,
        provider_config: BaseConfig,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        signed_json_body: bytes | None,
        original_data: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        timeout: float | httpx.Timeout,
        fake_stream: bool = False,
        client: HTTPHandler | None = None,
        json_mode: bool = False,
    ) -> tuple[object, dict[str, object]]:
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(
                {
                    "ssl_verify": litellm_params.get("ssl_verify", None),
                }
            )
        else:
            sync_httpx_client = client
        stream = True
        if fake_stream is True:
            stream = False

        response: Final = self._make_common_sync_call(
            sync_httpx_client=sync_httpx_client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data=data,
            signed_json_body=signed_json_body,
            timeout=timeout,
            litellm_params=litellm_params,
            stream=stream,
            logging_obj=logging_obj,
        )

        if fake_stream is True:
            model_response: Final[ModelResponse] = provider_config.transform_response(
                model=model,
                raw_response=response,
                model_response=litellm.ModelResponse(),
                logging_obj=logging_obj,
                request_data=original_data,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                encoding=None,
                json_mode=json_mode,
            )

            completion_stream: object = MockResponseIterator(model_response=model_response, json_mode=json_mode)
        else:
            completion_stream = provider_config.get_model_response_iterator_for_request(
                streaming_response=iter_sse_lines(response.iter_text()),
                sync_stream=True,
                json_mode=json_mode,
                optional_params=_OPTIONAL_PARAMS.validate_python(optional_params),
                logging_obj=logging_obj,
                litellm_params=litellm_params,
            )
            if isinstance(completion_stream, BaseModelResponseIterator):
                completion_stream.http_response = response

        # LOGGING
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response="first stream response received",
            additional_args={"complete_input_dict": data},
        )

        return completion_stream, dict(response.headers)

    async def acompletion_stream_function(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        custom_llm_provider: str,
        headers: dict[str, object],
        provider_config: BaseConfig,
        timeout: float | httpx.Timeout,
        logging_obj: LiteLLMLoggingObj,
        data: dict[str, object],
        litellm_params: dict[str, object],
        optional_params: dict[str, object],
        fake_stream: bool = False,
        client: AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
    ):
        if provider_config.has_custom_stream_wrapper is True and not fake_stream:
            return await provider_config.get_async_custom_stream_wrapper(
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                api_base=api_base,
                headers=headers,
                data=data,
                messages=messages,
                client=client,
                json_mode=json_mode,
                signed_json_body=signed_json_body,
                litellm_params=litellm_params,
                timeout=timeout,
            )

        completion_stream, _response_headers = await self.make_async_call_stream_helper(
            model=model,
            custom_llm_provider=custom_llm_provider,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data=data,
            messages=messages,
            logging_obj=logging_obj,
            timeout=timeout,
            fake_stream=fake_stream,
            client=client,
            litellm_params=litellm_params,
            optional_params=optional_params,
            json_mode=json_mode,
            signed_json_body=signed_json_body,
        )
        streamwrapper: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
            _response_headers=_response_headers,
        )
        return streamwrapper

    async def make_async_call_stream_helper(
        self,
        model: str,
        custom_llm_provider: str,
        provider_config: BaseConfig,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: list[AllMessageValues],
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        litellm_params: dict[str, object],
        optional_params: dict[str, object],
        fake_stream: bool = False,
        client: AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
    ) -> tuple[object, httpx.Headers]:
        """
        Helper function for making an async call with stream.

        Handles fake stream as well.
        """
        if client is None:
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client
        stream = True
        if fake_stream is True:
            stream = False

        response: Final = await self._make_common_async_call(
            async_httpx_client=async_httpx_client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data=data,
            signed_json_body=signed_json_body,
            timeout=timeout,
            litellm_params=litellm_params,
            stream=stream,
            logging_obj=logging_obj,
        )

        if fake_stream is True:
            model_response: Final[ModelResponse] = provider_config.transform_response(
                model=model,
                raw_response=response,
                model_response=litellm.ModelResponse(),
                logging_obj=logging_obj,
                request_data=data,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                encoding=None,
                json_mode=json_mode,
            )

            completion_stream: object = MockResponseIterator(model_response=model_response, json_mode=json_mode)
        else:
            completion_stream = provider_config.get_model_response_iterator_for_request(
                streaming_response=aiter_sse_lines(response.aiter_text()),
                sync_stream=False,
                json_mode=json_mode,
                optional_params=_OPTIONAL_PARAMS.validate_python(optional_params),
                logging_obj=logging_obj,
                litellm_params=litellm_params,
            )
            if isinstance(completion_stream, BaseModelResponseIterator):
                completion_stream.http_response = response
        # LOGGING
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response="first stream response received",
            additional_args={"complete_input_dict": data},
        )

        return completion_stream, response.headers

    def _add_stream_param_to_request_body(
        self,
        data: dict[str, object],
        provider_config: BaseConfig,
        fake_stream: bool,
    ) -> dict[str, object]:
        """
        Some providers like Bedrock invoke do not support the stream parameter in the request body, we only pass `stream` in the request body the provider supports it.
        """

        if fake_stream is True:
            # remove 'stream' from data
            new_data: Final = data.copy()
            new_data.pop("stream", None)
            return new_data
        if provider_config.supports_stream_param_in_request_body is True:
            data["stream"] = True
        return data

    def embedding(
        self,
        model: str,
        input: list,
        timeout: float,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str | None,
        optional_params: dict,
        litellm_params: dict,
        model_response: EmbeddingResponse,
        api_key: str | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        aembedding: bool | None = False,
        headers: dict[str, object] | None = None,
    ) -> EmbeddingResponse:
        provider_config: Final = ProviderConfigManager.get_provider_embedding_config(
            model=model, provider=litellm.LlmProviders(custom_llm_provider)
        )
        if provider_config is None:
            raise ValueError(f"Provider {custom_llm_provider} does not support embedding")
        embedding_extra_body: Final[Mapping[str, object] | None] = optional_params.pop("extra_body", None)
        # get config from model, custom llm provider
        headers = provider_config.validate_environment(
            api_key=api_key,
            headers=headers or {},
            model=model,
            messages=[],
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

        api_base = provider_config.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

        data: Final = provider_config.transform_embedding_request_for_call(
            model=model,
            input=input,
            optional_params=optional_params,
            headers=headers,
            api_base=api_base,
            extra_body=embedding_extra_body,
        )
        if embedding_extra_body:
            data.update(embedding_extra_body)

        # Some providers (e.g. OCI) require request signing after the body is built.
        # The default BaseConfig.sign_request returns (headers, None) — a no-op for
        # providers that don't need signing.
        headers, signed_body = provider_config.sign_request(
            headers=headers,
            optional_params=optional_params,
            request_data=data,
            api_base=api_base,
            api_key=api_key,
            model=model,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        if aembedding is True:
            return self.aembedding(
                request_data=data,
                api_base=api_base,
                headers=headers,
                model=model,
                custom_llm_provider=custom_llm_provider,
                provider_config=provider_config,
                model_response=model_response,
                logging_obj=logging_obj,
                api_key=api_key,
                timeout=timeout,
                client=client,
                optional_params=optional_params,
                litellm_params=litellm_params,
                signed_body=signed_body,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        try:
            if signed_body is not None:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=signed_body,
                    timeout=timeout,
                )
            else:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=json.dumps(data),
                    timeout=timeout,
                )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=provider_config,
            )

        return provider_config.transform_embedding_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=data,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

    async def aembedding(
        self,
        request_data: dict[str, object],
        api_base: str,
        headers: dict[str, object],
        model: str,
        custom_llm_provider: str,
        provider_config: BaseEmbeddingConfig,
        model_response: EmbeddingResponse,
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        signed_body: bytes | None = None,
    ) -> EmbeddingResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        try:
            if signed_body is not None:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=signed_body,
                    timeout=timeout,
                )
            else:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    json=request_data,
                    timeout=timeout,
                )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return provider_config.transform_embedding_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=request_data,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

    def rerank(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        provider_config: BaseRerankConfig,
        optional_rerank_params: dict[str, object],
        timeout: float | httpx.Timeout | None,
        model_response: RerankResponse,
        _is_async: bool = False,
        headers: dict[str, object] | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        litellm_params: dict[str, object] | None = None,
    ) -> RerankResponse:
        # get config from model, custom llm provider
        headers = provider_config.validate_environment(
            api_key=api_key,
            headers=headers or {},
            model=model,
            optional_params=optional_rerank_params,
            litellm_params=litellm_params,
        )

        api_base = provider_config.get_complete_url(
            api_base=api_base,
            model=model,
            optional_params=optional_rerank_params,
        )

        data: Final = provider_config.transform_rerank_request(
            model=model,
            optional_rerank_params=optional_rerank_params,
            headers=headers,
            litellm_params=litellm_params,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=optional_rerank_params.get("query", ""),
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        if _is_async is True:
            return self.arerank(
                model=model,
                request_data=data,
                custom_llm_provider=custom_llm_provider,
                provider_config=provider_config,
                logging_obj=logging_obj,
                model_response=model_response,
                api_base=api_base,
                headers=headers,
                api_key=api_key,
                timeout=timeout,
                client=client,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        try:
            response: Final = sync_httpx_client.post(
                url=api_base,
                headers=headers,
                data=json.dumps(data),
                timeout=timeout,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=provider_config,
            )

        return provider_config.transform_rerank_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=data,
        )

    async def arerank(
        self,
        model: str,
        request_data: dict[str, object],
        custom_llm_provider: str,
        provider_config: BaseRerankConfig,
        logging_obj: LiteLLMLoggingObj,
        model_response: RerankResponse,
        api_base: str,
        headers: dict[str, object],
        api_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> RerankResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=litellm.LlmProviders(custom_llm_provider))
        else:
            async_httpx_client = client
        try:
            response: Final = await async_httpx_client.post(
                url=api_base,
                headers=headers,
                data=json.dumps(request_data),
                timeout=timeout,
                logging_obj=logging_obj,
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return provider_config.transform_rerank_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=request_data,
        )

    def _prepare_decisions_request(
        self,
        model: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseDecisionsConfig,
        body: Mapping[str, object],
        logged_body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        headers: Mapping[str, str],
        litellm_params: Mapping[str, object],
    ) -> tuple[str, Mapping[str, str], Mapping[str, object]]:
        outbound_headers: Final = provider_config.validate_environment(
            headers=headers,
            model=model,
            api_key=api_key,
            litellm_params=litellm_params,
        )
        return self._prepare_decisions_request_with_headers(
            model=model,
            logging_obj=logging_obj,
            provider_config=provider_config,
            body=body,
            logged_body=logged_body,
            api_base=api_base,
            api_key=api_key,
            outbound_headers=outbound_headers,
        )

    async def _aprepare_decisions_request(
        self,
        model: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseDecisionsConfig,
        body: Mapping[str, object],
        logged_body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        headers: Mapping[str, str],
        litellm_params: Mapping[str, object],
    ) -> tuple[str, Mapping[str, str], Mapping[str, object]]:
        outbound_headers: Final = await provider_config.avalidate_environment(
            headers=headers,
            model=model,
            api_key=api_key,
            litellm_params=litellm_params,
        )
        return self._prepare_decisions_request_with_headers(
            model=model,
            logging_obj=logging_obj,
            provider_config=provider_config,
            body=body,
            logged_body=logged_body,
            api_base=api_base,
            api_key=api_key,
            outbound_headers=outbound_headers,
        )

    def _prepare_decisions_request_with_headers(
        self,
        model: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseDecisionsConfig,
        body: Mapping[str, object],
        logged_body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        outbound_headers: Mapping[str, str],
    ) -> tuple[str, Mapping[str, str], Mapping[str, object]]:
        url: Final = provider_config.get_complete_url(api_base=api_base, model=model)
        data: Final = dict(body)
        if logging_obj is not None:
            logging_obj.pre_call(
                input=dict(logged_body),
                api_key=api_key,
                model=model,
                additional_args={"api_base": url, "complete_input_dict": data, "headers": outbound_headers},
            )
        return url, outbound_headers, data

    @staticmethod
    def _session_already_stopped(error: httpx.HTTPError) -> bool:
        return isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 404

    def _stop_decisions_session(
        self,
        stop_url: str,
        post: Callable[[str, Mapping[str, str], bytes | None, Mapping[str, object]], httpx.Response],
        sign: Callable[..., tuple[Mapping[str, str], bytes | None]],
    ) -> bool:
        stop_headers, stop_body = sign(url=stop_url)
        try:
            post(stop_url, stop_headers, stop_body, {})
        except httpx.HTTPError as stop_error:
            return self._session_already_stopped(stop_error)
        except litellm.Timeout:
            return False
        return True

    async def _astop_decisions_session(
        self,
        stop_url: str,
        post: Callable[[str, Mapping[str, str], bytes | None, Mapping[str, object]], Awaitable[httpx.Response]],
        sign: Callable[..., tuple[Mapping[str, str], bytes | None]],
        signs_with_aws: bool,
    ) -> bool:
        stop_headers, stop_body = await run_aws_signing(sign, url=stop_url) if signs_with_aws else sign(url=stop_url)
        try:
            await post(stop_url, stop_headers, stop_body, {})
        except httpx.HTTPError as stop_error:
            return self._session_already_stopped(stop_error)
        except litellm.Timeout:
            return False
        return True

    @staticmethod
    def _send_decisions(
        send: Callable[[], httpx.Response],
        stop_session: Callable[[str], bool],
        provider_config: BaseDecisionsConfig,
        api_base: str,
    ) -> httpx.Response:
        try:
            return send()
        except httpx.HTTPError as error:
            stop_url: Final = provider_config.broken_session_stop_url(error, api_base)
            if stop_url is None or not stop_session(stop_url):
                raise
        return send()

    @staticmethod
    async def _asend_decisions(
        send: Callable[[], Awaitable[httpx.Response]],
        stop_session: Callable[[str], Awaitable[bool]],
        provider_config: BaseDecisionsConfig,
        api_base: str,
    ) -> httpx.Response:
        try:
            return await send()
        except httpx.HTTPError as error:
            stop_url: Final = provider_config.broken_session_stop_url(error, api_base)
            if stop_url is None or not await stop_session(stop_url):
                raise
        return await send()

    def decisions(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseDecisionsConfig,
        request: DecisionsIRRequest,
        body: Mapping[str, object],
        logged_body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        headers: Mapping[str, str],
        timeout: float | httpx.Timeout | None,
        litellm_params: Mapping[str, object],
        client: HTTPHandler | None = None,
    ) -> DecisionsIRResponse:
        url, outbound_headers, data = self._prepare_decisions_request(
            model=model,
            logging_obj=logging_obj,
            provider_config=provider_config,
            body=body,
            logged_body=logged_body,
            api_base=api_base,
            api_key=api_key,
            headers=headers,
            litellm_params=litellm_params,
        )
        sign: Final = partial(
            provider_config.sign_request,
            headers=outbound_headers,
            api_base=api_base,
            api_key=api_key,
            litellm_params=litellm_params,
        )
        sync_httpx_client: Final = client if client is not None else get_httpx_client()

        def post(
            target: str, target_headers: Mapping[str, str], content: bytes | None, payload: Mapping[str, object]
        ) -> httpx.Response:
            return sync_httpx_client.post(
                target,
                content=content,
                json=dict(payload) if content is None else None,
                headers=dict(target_headers),
                timeout=timeout,
                logging_obj=logging_obj,
            )

        def send() -> httpx.Response:
            signed_headers, signed_body = sign(url=url, body=data)
            return post(url, signed_headers, signed_body, data)

        try:
            response: Final = self._send_decisions(
                send=send,
                stop_session=partial(self._stop_decisions_session, post=post, sign=partial(sign, body={})),
                provider_config=provider_config,
                api_base=api_base,
            )
        except httpx.HTTPError as e:
            raise self._handle_error(e=e, provider_config=provider_config)
        return provider_config.transform_decisions_response(
            model=model, custom_llm_provider=custom_llm_provider, raw_response=response, request=request
        )

    async def adecisions(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseDecisionsConfig,
        request: DecisionsIRRequest,
        body: Mapping[str, object],
        logged_body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        headers: Mapping[str, str],
        timeout: float | httpx.Timeout | None,
        litellm_params: Mapping[str, object],
        client: AsyncHTTPHandler | None = None,
    ) -> DecisionsIRResponse:
        url, outbound_headers, data = await self._aprepare_decisions_request(
            model=model,
            logging_obj=logging_obj,
            provider_config=provider_config,
            body=body,
            logged_body=logged_body,
            api_base=api_base,
            api_key=api_key,
            headers=headers,
            litellm_params=litellm_params,
        )
        sign: Final = partial(
            provider_config.sign_request,
            headers=outbound_headers,
            api_base=api_base,
            api_key=api_key,
            litellm_params=litellm_params,
        )
        signs_with_aws: Final = provider_config.signs_with_aws(api_base)
        async_httpx_client: Final = (
            client
            if client is not None
            else get_async_httpx_client(
                llm_provider=next(
                    (member for member in litellm.LlmProviders if member.value == custom_llm_provider),
                    custom_llm_provider,
                )
            )
        )

        async def post(
            target: str, target_headers: Mapping[str, str], content: bytes | None, payload: Mapping[str, object]
        ) -> httpx.Response:
            return await async_httpx_client.post(
                target,
                content=content,
                json=dict(payload) if content is None else None,
                headers=dict(target_headers),
                timeout=timeout,
                logging_obj=logging_obj,
            )

        async def send() -> httpx.Response:
            signed_headers, signed_body = (
                await run_aws_signing(sign, url=url, body=data) if signs_with_aws else sign(url=url, body=data)
            )
            return await post(url, signed_headers, signed_body, data)

        try:
            response: Final = await self._asend_decisions(
                send=send,
                stop_session=partial(
                    self._astop_decisions_session,
                    post=post,
                    sign=partial(sign, body={}),
                    signs_with_aws=signs_with_aws,
                ),
                provider_config=provider_config,
                api_base=api_base,
            )
        except httpx.HTTPError as e:
            raise self._handle_error(e=e, provider_config=provider_config)
        return provider_config.transform_decisions_response(
            model=model, custom_llm_provider=custom_llm_provider, raw_response=response, request=request
        )

    def _prepare_extraction_request(
        self,
        model: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseExtractionConfig,
        body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        headers: Mapping[str, str],
        litellm_params: Mapping[str, object],
    ) -> tuple[str, Mapping[str, str]]:
        outbound_headers: Final = provider_config.validate_environment(
            headers=headers,
            model=model,
            api_key=api_key,
            litellm_params=litellm_params,
        )
        url: Final = provider_config.get_complete_url(api_base=api_base, model=model)
        if logging_obj is not None:
            logging_obj.pre_call(  # pyright: ignore[reportUnknownMemberType]  # Logging.pre_call is untyped
                input=dict(body),
                api_key=api_key,
                model=model,
                additional_args={"api_base": url, "complete_input_dict": dict(body), "headers": outbound_headers},
            )
        return url, outbound_headers

    def extraction(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseExtractionConfig,
        body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        headers: Mapping[str, str],
        timeout: float | httpx.Timeout | None,
        litellm_params: Mapping[str, object],
        client: HTTPHandler | None = None,
    ) -> ExtractionResponse:
        url, outbound_headers = self._prepare_extraction_request(
            model=model,
            logging_obj=logging_obj,
            provider_config=provider_config,
            body=body,
            api_base=api_base,
            api_key=api_key,
            headers=headers,
            litellm_params=litellm_params,
        )
        sync_httpx_client: Final = client if client is not None else get_httpx_client()
        try:
            response: Final = sync_httpx_client.post(  # pyright: ignore[reportUnknownMemberType]  # untyped
                url,
                json=dict(body),
                headers=dict(outbound_headers),
                timeout=timeout,
                logging_obj=logging_obj,
            )
        except httpx.HTTPError as e:
            raise self._handle_error(e=e, provider_config=provider_config)
        return provider_config.transform_extraction_response(
            model=model, custom_llm_provider=custom_llm_provider, raw_response=response
        )

    async def aextraction(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj | None,
        provider_config: BaseExtractionConfig,
        body: Mapping[str, object],
        api_base: str,
        api_key: str | None,
        headers: Mapping[str, str],
        timeout: float | httpx.Timeout | None,
        litellm_params: Mapping[str, object],
        client: AsyncHTTPHandler | None = None,
    ) -> ExtractionResponse:
        url, outbound_headers = self._prepare_extraction_request(
            model=model,
            logging_obj=logging_obj,
            provider_config=provider_config,
            body=body,
            api_base=api_base,
            api_key=api_key,
            headers=headers,
            litellm_params=litellm_params,
        )
        async_httpx_client: Final = (
            client
            if client is not None
            else get_async_httpx_client(llm_provider=litellm.LlmProviders(custom_llm_provider))
        )
        try:
            response: Final = await async_httpx_client.post(  # pyright: ignore[reportUnknownMemberType]  # untyped
                url,
                json=dict(body),
                headers=dict(outbound_headers),
                timeout=timeout,
                logging_obj=logging_obj,
            )
        except httpx.HTTPError as e:
            raise self._handle_error(e=e, provider_config=provider_config)
        return provider_config.transform_extraction_response(
            model=model, custom_llm_provider=custom_llm_provider, raw_response=response
        )

    def _prepare_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        headers: dict[str, object] | None,
        provider_config: BaseAudioTranscriptionConfig,
    ) -> tuple[dict, str, dict | bytes | None, dict | None]:
        """
        Shared logic for preparing audio transcription requests.
        Returns: (headers, complete_url, data, files)
        """
        # Handle the response based on type
        from litellm.llms.base_llm.audio_transcription.transformation import (
            AudioTranscriptionRequestData,
        )

        headers = provider_config.validate_environment(
            api_key=api_key,
            headers=headers or {},
            model=model,
            messages=[],
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

        complete_url: Final = provider_config.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

        # Transform the request to get data
        transformed_result: Final = provider_config.transform_audio_transcription_request(
            model=model,
            audio_file=audio_file,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

        # All providers now return AudioTranscriptionRequestData
        if not isinstance(transformed_result, AudioTranscriptionRequestData):
            raise ValueError(f"Provider {provider_config.__class__.__name__} must return AudioTranscriptionRequestData")

        data: Final = transformed_result.data
        files: Final = transformed_result.files
        if transformed_result.content_type is not None:
            headers["Content-Type"] = transformed_result.content_type

        ## LOGGING
        logging_obj.pre_call(
            input=optional_params.get("query", ""),
            api_key=api_key,
            additional_args={
                "complete_input_dict": data or {},
                "api_base": complete_url,
                "headers": headers,
            },
        )

        return headers, complete_url, data, files

    def _transform_audio_transcription_response(
        self,
        provider_config: BaseAudioTranscriptionConfig,
        model: str,
        response: httpx.Response,
        model_response: TranscriptionResponse,
        logging_obj: LiteLLMLoggingObj,
        optional_params: Mapping[str, object],
        api_key: str | None,
    ) -> TranscriptionResponse:
        """Shared logic for transforming audio transcription responses."""
        transformed: Final = provider_config.transform_audio_transcription_response_for_request(
            model=model,
            raw_response=response,
            optional_params=optional_params,
        )
        set_provider_response_headers_in_hidden_params(transformed, response.headers)
        if not provider_config.supports_subtitle_synthesis:
            return transformed
        requested_format: Final = optional_params.get("response_format")
        if not isinstance(requested_format, str) or requested_format not in SUBTITLE_RESPONSE_FORMATS:
            return transformed
        document: Final = synthesize_subtitle_document(
            words=transformed.get("words"),
            response_format=requested_format,
        )
        if document is not None:
            transformed.text = document
        if "words" in transformed:
            delattr(transformed, "words")
        return transformed

    def audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        max_retries: int,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        custom_llm_provider: str,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        atranscription: bool = False,
        headers: dict[str, object] | None = None,
        provider_config: BaseAudioTranscriptionConfig | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> TranscriptionResponse | Coroutine[object, object, TranscriptionResponse]:
        if provider_config is None:
            raise ValueError(f"No provider config found for model: {model} and provider: {custom_llm_provider}")

        if atranscription is True:
            return self.async_audio_transcriptions(
                model=model,
                audio_file=audio_file,
                optional_params=optional_params,
                litellm_params=litellm_params,
                model_response=model_response,
                timeout=timeout,
                max_retries=max_retries,
                logging_obj=logging_obj,
                api_key=api_key,
                api_base=api_base,
                custom_llm_provider=custom_llm_provider,
                client=client,
                headers=headers,
                provider_config=provider_config,
                shared_session=shared_session,
            )

        # Prepare the request
        (
            headers,
            complete_url,
            data,
            files,
        ) = self._prepare_audio_transcription_request(
            model=model,
            audio_file=audio_file,
            optional_params=optional_params,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
            api_key=api_key,
            api_base=api_base,
            headers=headers,
            provider_config=provider_config,
        )

        if client is None or not isinstance(client, HTTPHandler):
            client = get_httpx_client()

        json_data: Final[dict[str, object] | None] = data if files is None and isinstance(data, dict) else None

        try:
            response: Final = client.post(
                url=complete_url,
                headers=headers,
                data=data if json_data is None else None,
                files=files,
                json=json_data,
                timeout=timeout,
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return self._transform_audio_transcription_response(
            provider_config=provider_config,
            model=model,
            response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            optional_params=optional_params,
            api_key=api_key,
        )

    async def async_audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        max_retries: int,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        custom_llm_provider: str,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        headers: dict[str, object] | None = None,
        provider_config: BaseAudioTranscriptionConfig | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> TranscriptionResponse:
        if provider_config is None:
            raise ValueError(f"No provider config found for model: {model} and provider: {custom_llm_provider}")

        # Prepare the request
        (
            headers,
            complete_url,
            data,
            files,
        ) = self._prepare_audio_transcription_request(
            model=model,
            audio_file=audio_file,
            optional_params=optional_params,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
            api_key=api_key,
            api_base=api_base,
            headers=headers,
            provider_config=provider_config,
        )

        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        json_data: Final[dict[str, object] | None] = data if files is None and isinstance(data, dict) else None

        try:
            response: Final = await async_httpx_client.post(
                url=complete_url,
                headers=headers,
                data=data if json_data is None else None,
                files=files,
                json=json_data,
                timeout=timeout,
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return self._transform_audio_transcription_response(
            provider_config=provider_config,
            model=model,
            response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            optional_params=optional_params,
            api_key=api_key,
        )

    def search(
        self,
        query: str | list[str],
        optional_params: dict[str, object],
        timeout: float | httpx.Timeout,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        custom_llm_provider: str,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        asearch: bool = False,
        headers: dict[str, object] | None = None,
        provider_config: BaseSearchConfig | None = None,
    ) -> SearchResponse | Coroutine[object, object, SearchResponse]:
        """
        Sync Search handler.
        """
        if provider_config is None:
            raise ValueError(f"No provider config found for provider: {custom_llm_provider}")

        if asearch is True:
            return self.async_search(
                query=query,
                optional_params=optional_params,
                timeout=timeout,
                logging_obj=logging_obj,
                api_key=api_key,
                api_base=api_base,
                custom_llm_provider=custom_llm_provider,
                client=client,
                headers=headers,
                provider_config=provider_config,
            )

        # Validate environment and get headers
        headers = provider_config.validate_environment(
            api_key=api_key,
            api_base=api_base,
            headers=headers or {},
        )

        # Transform the request
        data: Final[dict[str, object] | list[dict[str, object]]] = provider_config.transform_search_request(
            query=query,
            optional_params=optional_params,
        )

        # Get complete URL (pass data for providers that need request body for URL construction)
        complete_url: Final = provider_config.get_complete_url(
            api_base=api_base,
            optional_params=optional_params,
            data=data,
            api_key=api_key,
        )

        signed_headers, signed_json_body = provider_config.sign_request(
            headers=headers,
            optional_params=optional_params,
            request_data=data,
            api_base=complete_url,
            api_key=api_key,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=query if isinstance(query, str) else str(query),
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "api_base": complete_url,
                "headers": headers,
            },
        )

        if client is None or not isinstance(client, HTTPHandler):
            client = get_httpx_client()

        # Check HTTP method from provider config
        http_method: Final = provider_config.get_http_method()

        try:
            if http_method == "GET":
                # Make GET request (URL already contains query params from get_complete_url)
                # Note: timeout is set on the client itself, not per-request for GET
                response = client.get(
                    url=complete_url,
                    headers=signed_headers,
                )
                response.raise_for_status()
            else:
                # A signed body must be sent verbatim, re-serializing it would break the signature
                response = client.post(
                    url=complete_url,
                    headers=signed_headers,
                    data=signed_json_body,
                    json=data if signed_json_body is None else None,
                    timeout=timeout,
                )
        except httpx.HTTPStatusError as e:
            raise with_provider_reply(provider_config.get_http_error_class(e), e.response)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return provider_config.transform_search_response(
            raw_response=response,
            logging_obj=logging_obj,
            optional_params=optional_params,
        )

    async def async_search(
        self,
        query: str | list[str],
        optional_params: dict[str, object],
        timeout: float | httpx.Timeout,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        custom_llm_provider: str,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        headers: dict[str, object] | None = None,
        provider_config: BaseSearchConfig | None = None,
    ) -> SearchResponse:
        """
        Async Search handler.
        """
        if provider_config is None:
            raise ValueError(f"No provider config found for provider: {custom_llm_provider}")

        # Validate environment and get headers
        headers = await run_off_loop_if_aws(
            provider_config,
            provider_config.validate_environment,
            api_key=api_key,
            api_base=api_base,
            headers=headers or {},
        )

        # Transform the request first
        data: Final[dict[str, object] | list[dict[str, object]]] = await run_off_loop_if_aws(
            provider_config,
            provider_config.transform_search_request,
            query=query,
            optional_params=optional_params,
            api_key=api_key,
            api_base=api_base,
            headers=headers or {},
        )

        # Get complete URL (pass data for providers that need request body for URL construction)
        complete_url: Final = provider_config.get_complete_url(
            api_base=api_base,
            optional_params=optional_params,
            data=data,
            api_key=api_key,
        )

        signed_headers, signed_json_body = await run_off_loop_if_aws(
            provider_config,
            provider_config.sign_request,
            headers=headers,
            optional_params=optional_params,
            request_data=data,
            api_base=complete_url,
            api_key=api_key,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=query if isinstance(query, str) else str(query),
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "api_base": complete_url,
                "headers": headers,
            },
        )

        if client is None or not isinstance(client, AsyncHTTPHandler):
            # For search providers, use special Search provider type
            from litellm.types.llms.custom_http import httpxSpecialProvider

            async_httpx_client = get_async_httpx_client(llm_provider=httpxSpecialProvider.Search)
        else:
            async_httpx_client = client

        # Check HTTP method from provider config
        http_method: Final = provider_config.get_http_method().upper()

        try:
            if http_method == "GET":
                # Make async GET request (URL already contains query params from get_complete_url)
                # Note: timeout is set on the client itself, not per-request for GET
                response = await async_httpx_client.get(
                    url=complete_url,
                    headers=signed_headers,
                )
                response.raise_for_status()
            else:
                # A signed body must be sent verbatim, re-serializing it would break the signature
                response = await async_httpx_client.post(
                    url=complete_url,
                    headers=signed_headers,
                    data=signed_json_body,
                    json=data if signed_json_body is None else None,
                    timeout=timeout,
                )
        except httpx.HTTPStatusError as e:
            raise with_provider_reply(provider_config.get_http_error_class(e), e.response)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return provider_config.transform_search_response(
            raw_response=response,
            logging_obj=logging_obj,
            optional_params=optional_params,
        )

    @staticmethod
    def _anthropic_messages_recovery_trigger(
        status_code: int,
        error_text: str,
        *,
        native_output_rebuild: bool,
    ) -> str:
        if native_output_rebuild:
            return "native_output_rebuild"
        from litellm.llms.anthropic.common_utils import (
            is_anthropic_missing_leading_thinking_error,
            is_anthropic_thinking_binding_mismatch_error,
            is_anthropic_thinking_strip_error,
            is_anthropic_tool_use_id_pattern_error,
            is_claude_strict_tools_rejection,
        )

        strips_thinking: Final = (
            is_anthropic_thinking_strip_error(error_text)
            or is_anthropic_missing_leading_thinking_error(error_text)
            or is_anthropic_thinking_binding_mismatch_error(error_text)
        )
        triggers: Final = tuple(
            name
            for name, matched in (
                ("thinking_strip", status_code == 400 and strips_thinking),
                ("tool_use_id_rename", status_code == 400 and is_anthropic_tool_use_id_pattern_error(error_text)),
                ("strict_tools_drop", is_claude_strict_tools_rejection(status_code, error_text)),
            )
            if matched
        )
        return ",".join(triggers) if triggers else "http_error_retry"

    @staticmethod
    def _build_recovered_provider_error(
        *,
        attempt: int,
        status_code: int,
        raw_text: str,
        trigger: str,
    ) -> StandardLoggingRecoveredProviderError:
        return build_recovered_provider_error(
            attempt=attempt,
            status_code=status_code,
            raw_text=raw_text,
            trigger=trigger,
        )

    @staticmethod
    def _snapshot_original_request_before_retry(
        logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
    ) -> None:
        from litellm.litellm_core_utils.litellm_logging import try_deepcopy_for_retry

        details: Final = logging_obj.model_call_details
        if "messages" in request_body and details.get("messages") is request_body["messages"]:
            copied_messages: Final = try_deepcopy_for_retry(request_body["messages"])
            if copied_messages is not None:
                details.update({"messages": copied_messages})
        additional_args: Final[object] = details.get("additional_args")
        if (
            isinstance(additional_args, dict)
            and "complete_input_dict" in additional_args
            and additional_args["complete_input_dict"] is request_body
        ):
            copied_body: Final = try_deepcopy_for_retry(request_body)
            if copied_body is not None:
                additional_args["complete_input_dict"] = copied_body

    def _record_anthropic_messages_recovery_attempt(
        self,
        *,
        error: httpx.HTTPStatusError,
        model: str,
        failed_attempt: int,
        max_attempts: int,
        native_output_rebuild: bool,
        logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
    ) -> StandardLoggingRecoveredProviderError:
        raw_status: Final[object] = getattr(error.response, "status_code", 0)
        status_code: Final[int] = raw_status if isinstance(raw_status, int) else 0
        raw_text_attr: Final = attribute_or_none(error.response, "text")
        raw_text: Final[str] = raw_text_attr if isinstance(raw_text_attr, str) else str(error)
        trigger: Final[str] = self._anthropic_messages_recovery_trigger(
            status_code,
            raw_text,
            native_output_rebuild=native_output_rebuild,
        )
        verbose_logger.warning(
            "Anthropic /v1/messages: retrying after a recoverable HTTP error "
            "(status=%s, trigger=%s, model=%s, attempt=%s/%s).",
            status_code,
            trigger,
            model,
            failed_attempt + 1,
            max_attempts,
        )
        if failed_attempt == 1:
            self._snapshot_original_request_before_retry(logging_obj, request_body)
        return self._build_recovered_provider_error(
            attempt=failed_attempt,
            status_code=status_code,
            raw_text=raw_text,
            trigger=trigger,
        )

    async def _async_post_anthropic_messages_with_http_error_retry(
        self,
        async_httpx_client: AsyncHTTPHandler,
        request_url: str,
        headers: dict[str, object],
        # str when the caller passes a pre-serialized (unsigned) body to avoid
        # re-dumping; bytes when a provider signed the request (e.g. Bedrock).
        signed_json_body: str | bytes | None,
        request_body: dict[str, object],
        stream: bool,
        logging_obj: LiteLLMLoggingObj,
        provider_config: BaseAnthropicMessagesConfig,
        litellm_params: GenericLiteLLMParams,
        api_key: str | None,
        model: str,
        timeout: float | httpx.Timeout | None = None,
        rebuild_without_native_output: Callable[[], Mapping[str, object]] | None = None,
        caller_messages: Sequence[object] = (),
    ) -> httpx.Response:
        max_attempts: Final = max(provider_config.max_retry_on_anthropic_messages_http_error, 1)
        litellm_params_dict: Final = dict(litellm_params)
        optional_params_dict: Final = dict(litellm_params)
        recovered_errors: tuple[httpx.HTTPStatusError, ...] = ()  # rebind-ok: a rebuilt body replays every recovery
        recovered_records: tuple[StandardLoggingRecoveredProviderError, ...] = ()  # rebind-ok: per-attempt records
        while True:
            try:
                response = await async_httpx_client.post(
                    url=request_url,
                    headers=headers,
                    data=signed_json_body or json.dumps(request_body),
                    stream=stream or False,
                    logging_obj=logging_obj,
                    timeout=timeout,
                )
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as e:
                rebuild_body = (
                    rebuild_without_native_output
                    if rebuild_without_native_output is not None
                    and provider_config.should_retry_anthropic_messages_without_native_output(
                        e=e, request_body=request_body, model=model
                    )
                    else None
                )
                counted_retries = provider_config.counted_anthropic_messages_http_error_retries(recovered_errors)
                hit_max_attempt = counted_retries + 1 == max_attempts
                should_retry = provider_config.should_retry_anthropic_messages_on_http_error(
                    e=e,
                    litellm_params=litellm_params_dict,
                    request_body=request_body,
                    caller_messages=caller_messages,
                    earlier_errors=recovered_errors,
                )
                if rebuild_body is None and (hit_max_attempt or not should_retry):
                    raise self._handle_error(e=e, provider_config=provider_config)
                if logging_obj.baseline_cache_context is not None:
                    await logging_obj.invalidate_baseline_cache_estimate("retried_request")
                recovered_records = (
                    *recovered_records,
                    self._record_anthropic_messages_recovery_attempt(
                        error=e,
                        model=model,
                        failed_attempt=len(recovered_records) + 1,
                        max_attempts=max_attempts,
                        native_output_rebuild=rebuild_body is not None,
                        logging_obj=logging_obj,
                        request_body=request_body,
                    ),
                )
                if rebuild_body is not None:
                    request_body.clear()
                    request_body.update(rebuild_body())
                    for recovered_index, recovered_error in enumerate(recovered_errors):
                        provider_config.transform_anthropic_messages_request_on_http_error(
                            e=recovered_error,
                            request_data=request_body,
                            final_retry=provider_config.counted_anthropic_messages_http_error_retries(
                                recovered_errors[:recovered_index]
                            )
                            + 2
                            == max_attempts,
                            earlier_errors=recovered_errors[:recovered_index],
                            caller_messages=caller_messages,
                        )
                else:
                    provider_config.transform_anthropic_messages_request_on_http_error(
                        e=e,
                        request_data=request_body,
                        final_retry=counted_retries + 2 == max_attempts,
                        earlier_errors=recovered_errors,
                        caller_messages=caller_messages,
                    )
                    recovered_errors = (*recovered_errors, e)
                headers, signed_json_body = await run_off_loop_if_aws(
                    provider_config,
                    provider_config.sign_request,
                    headers=headers,
                    optional_params=optional_params_dict,
                    request_data=request_body,
                    api_base=request_url,
                    api_key=api_key,
                    stream=stream,
                    fake_stream=False,
                    model=model,
                )
                logging_obj.record_recovered_provider_errors(
                    recovered_records,
                    retried_request_body=request_body,
                )
            except Exception as e:
                raise self._handle_error(e=e, provider_config=provider_config)

    @staticmethod
    def _resolve_anthropic_messages_timeout(
        litellm_params: GenericLiteLLMParams,
        stream: bool,
        custom_llm_provider: str,
    ) -> float | httpx.Timeout | None:
        from litellm.litellm_core_utils.completion_timeout import CompletionTimeout, StreamKind
        from litellm.litellm_core_utils.request_timeout_resolver import (
            get_configured_request_timeout,
        )
        from litellm.utils import supports_httpx_timeout

        stream_timeout: Final = litellm_params.get("stream_timeout") if stream else None
        timeout_param: Final = litellm_params.get("timeout")
        model_timeout: Final = timeout_param if isinstance(timeout_param, (int, float, str, httpx.Timeout)) else None
        request_timeout: Final = litellm_params.get("request_timeout")
        global_timeout: Final = get_configured_request_timeout()
        if stream_timeout is None and model_timeout is None and request_timeout is None and global_timeout is None:
            return None
        return CompletionTimeout.resolve(
            model_timeout,
            {"stream_timeout": stream_timeout, "request_timeout": request_timeout},
            custom_llm_provider,
            global_timeout=global_timeout,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.LIVE if stream else StreamKind.NOT_STREAMED,
        )

    async def async_anthropic_messages_handler(
        self,
        model: str,
        messages: list[dict[str, object]],
        anthropic_messages_provider_config: BaseAnthropicMessagesConfig,
        anthropic_messages_optional_request_params: dict[str, object],
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        client: AsyncHTTPHandler | None = None,
        extra_headers: dict[str, object] | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        stream: bool | None = False,
        kwargs: dict[str, object] | None = None,
    ) -> AnthropicMessagesResponse | AsyncIterator:
        from litellm.litellm_core_utils.get_provider_specific_headers import (
            ProviderSpecificHeaderUtils,
        )

        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=litellm.LlmProviders.ANTHROPIC)
        else:
            async_httpx_client = client

        # Prepare headers
        kwargs = kwargs or {}
        kwargs_for_agentic: Final = self._agentic_hook_kwargs(kwargs=kwargs, api_key=api_key, api_base=api_base)
        provider_specific_header: Final = cast(
            litellm.types.utils.ProviderSpecificHeader | Sequence[litellm.types.utils.ProviderSpecificHeader] | None,
            kwargs.get("provider_specific_header", None),
        )
        provider_specific_headers: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
            provider_specific_header=provider_specific_header,
            custom_llm_provider=custom_llm_provider,
            native_anthropic_messages=anthropic_messages_provider_config.is_native_messages_route(),
        )
        forwarded_headers: Final = kwargs.get("headers", None)
        # Also check for extra_headers in kwargs (from config or direct calls)
        extra_headers_from_kwargs: Final = kwargs.get("extra_headers", None)
        merged_headers: Final = _merge_messages_header_sources(
            _header_items(forwarded_headers), _header_items(extra_headers_from_kwargs), provider_specific_headers
        )
        filtered_params: Final = reduce(
            delete_nested_value,
            (path for path in iter_items(litellm_params.get("additional_drop_params") or ()) if isinstance(path, str)),
            anthropic_messages_optional_request_params,
        )
        stamp: Final = current_messages_key_hash_stamp()
        request_params: Final = (
            {
                **filtered_params,
                "metadata": {**(as_str_mapping(filtered_params.get("metadata")) or {}), "user_id": stamp.key_hash},
            }
            if stamp is not None and anthropic_messages_provider_config.is_native_messages_route()
            else filtered_params
        )
        filters_beta_headers: Final = anthropic_messages_provider_config.should_filter_anthropic_beta_headers()
        if request_params.get("safeguards") is not None and filters_beta_headers:
            await aload_beta_headers_config()
        default_affinity_header: Final = get_provider_affinity_header(api_base)
        try:
            affinity_headers: Final = (
                add_provider_affinity_header(
                    merged_headers, litellm_params, default_affinity_header, ANTHROPIC_MESSAGES_PROTOCOL_HEADERS
                )
                if default_affinity_header is not None or litellm_params.provider_affinity_header is not None
                else dict(merged_headers)
            )
        except ValueError as affinity_error:
            raise litellm.BadRequestError(
                message=str(affinity_error), model=model, llm_provider=custom_llm_provider
            ) from affinity_error
        (
            headers,
            api_base,
        ) = await anthropic_messages_provider_config.avalidate_anthropic_messages_environment(
            headers=affinity_headers,
            model=model,
            messages=messages,
            optional_params=request_params,
            litellm_params=dict(litellm_params),
            api_key=api_key,
            api_base=api_base,
        )

        if filters_beta_headers and headers.get("anthropic-beta") is not None:
            await aload_beta_headers_config()
            headers = update_headers_with_filtered_beta(
                headers=headers,
                provider=custom_llm_provider,
                keep=anthropic_messages_provider_config.model_specific_anthropic_betas(model, litellm_params)
                | anthropic_messages_provider_config.request_specific_anthropic_betas(request_params),
            )

        from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

        explicit_vertex_location: Final = VertexBase.explicit_vertex_ai_location(MappingProxyType(dict(litellm_params)))
        vertex_location_params: Final = (
            MappingProxyType({"vertex_location": explicit_vertex_location})
            if explicit_vertex_location
            else MappingProxyType({})
        )
        logging_obj.update_from_kwargs(
            kwargs=kwargs,
            model=model,
            optional_params=dict(anthropic_messages_optional_request_params),
            litellm_params={
                "preset_cache_key": None,
                "stream_response": {},
                "model_info": kwargs.get("model_info"),
                **litellm_params.per_second_pricing(),
                **vertex_location_params,
                **anthropic_messages_optional_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        native_output_fallback_params: Final = anthropic_messages_provider_config.native_output_fallback_litellm_params(
            model=model,
            anthropic_messages_optional_request_params=_OPTIONAL_PARAMS.validate_python(request_params),
            litellm_params=litellm_params,
        )
        rebuild_without_native_output: Final = (
            None
            if native_output_fallback_params is None
            else partial[Mapping[str, object]](
                anthropic_messages_provider_config.transform_anthropic_messages_request,
                model=model,
                messages=copy.deepcopy(_JSON_OBJECTS.validate_python(messages)),
                anthropic_messages_optional_request_params=copy.deepcopy(_JSON_OBJECT.validate_python(request_params)),
                litellm_params=native_output_fallback_params,
                headers=_JSON_OBJECT.validate_python(headers),
            )
        )

        # Prepare request body
        request_body: Final = anthropic_messages_provider_config.transform_anthropic_messages_request(
            model=model,
            messages=messages,
            anthropic_messages_optional_request_params=dict(request_params),
            litellm_params=litellm_params,
            headers=headers,
        )
        logging_obj.stream = stream
        logging_obj.model_call_details.update(request_body)

        # Make the request
        request_url: Final = await run_off_loop_if_aws(
            anthropic_messages_provider_config,
            anthropic_messages_provider_config.get_complete_url,
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=dict(
                litellm_params
            ),  # this uses the invoke config, which expects aws_* params in optional_params
            litellm_params=dict(litellm_params),
            stream=stream,
        )

        headers, signed_json_body = await run_off_loop_if_aws(
            anthropic_messages_provider_config,
            anthropic_messages_provider_config.sign_request,
            headers=headers,
            optional_params=dict(litellm_params),  # dynamic aws_* params are passed under litellm_params
            request_data=request_body,
            api_base=request_url,
            api_key=api_key,
            stream=stream,
            fake_stream=False,
            model=model,
        )

        # The request body was serialized once for the pre-call log input and
        # again for the wire (json.dumps is O(payload), large for long-context
        # Claude Code history). Serialize once and reuse for both. Only when
        # the provider didn't sign the request (sign_request no-op for the
        # native anthropic path -> signed_json_body is None); signed providers
        # (e.g. Bedrock) keep their signed body untouched. The HTTP-error
        # retry path mutates + re-signs the body, so it still re-serializes
        # internally -- this only deduplicates the success path.
        request_body_json: Final = json.dumps(request_body)

        logging_obj.pre_call(
            input=[{"role": "user", "content": request_body_json}],
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": str(request_url),
                "headers": headers,
            },
        )

        applied_timeout: Final = self._resolve_anthropic_messages_timeout(
            litellm_params=litellm_params,
            stream=stream or False,
            custom_llm_provider=custom_llm_provider,
        )
        if applied_timeout is not None:
            logging_obj.record_applied_timeout(applied_timeout)
        response: Final = await self._async_post_anthropic_messages_with_http_error_retry(
            async_httpx_client=async_httpx_client,
            request_url=request_url,
            headers=headers,
            signed_json_body=(signed_json_body if signed_json_body is not None else request_body_json),
            request_body=request_body,
            stream=stream or False,
            logging_obj=logging_obj,
            provider_config=anthropic_messages_provider_config,
            litellm_params=litellm_params,
            api_key=api_key,
            model=model,
            timeout=applied_timeout,
            rebuild_without_native_output=rebuild_without_native_output,
            caller_messages=messages,
        )

        # used for logging + cost tracking
        logging_obj.model_call_details["httpx_response"] = response
        logging_obj.model_call_details["response_headers"] = dict(response.headers)

        initial_response: AsyncIterator | AnthropicMessagesResponse
        if stream:
            from litellm.llms.anthropic.messages.native.streaming_iterator import (
                AnthropicMessagesStreamingResponse,
                anthropic_messages_stream_hidden_params,
            )

            completion_stream: Final = anthropic_messages_provider_config.get_async_streaming_response_iterator(
                model=model,
                httpx_response=response,
                request_body=request_body,
                litellm_logging_obj=logging_obj,
            )
            stream_hidden_params: Final = anthropic_messages_stream_hidden_params(response.headers)

            if not self._has_agentic_completion_hook(logging_obj):
                # No callback overrides async_should_run_agentic_loop, so the
                # agentic wrapper's only effect would be buffering every chunk
                # and rebuilding the response from SSE at end-of-stream to call
                # hooks that all return (False, {}). Stream through directly and
                # skip that per-chunk + end-of-stream overhead.
                return AnthropicMessagesStreamingResponse(
                    completion_stream=completion_stream,
                    hidden_params=stream_hidden_params,
                )

            from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import (
                AgenticAnthropicStreamingIterator,
            )

            held_back_tool_names: Final = self._server_fulfilled_tools_in_request(
                logging_obj=logging_obj,
                tools=request_params.get("tools"),
            )
            initial_response = AgenticAnthropicStreamingIterator(
                completion_stream=completion_stream,
                http_handler=self,
                model=model,
                messages=messages,
                anthropic_messages_provider_config=anthropic_messages_provider_config,
                anthropic_messages_optional_request_params=request_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                kwargs=kwargs_for_agentic,
                hold_back=bool(held_back_tool_names),
                server_fulfilled_tool_names=held_back_tool_names,
            )
            return AnthropicMessagesStreamingResponse(
                completion_stream=initial_response,
                hidden_params=stream_hidden_params,
            )
        else:
            logging_obj.record_native_messages_logging_override(
                response, anthropic_messages_provider_config.get_anthropic_messages_logging_config()
            )
            initial_response = anthropic_messages_provider_config.transform_anthropic_messages_response(
                model=model,
                raw_response=response,
                logging_obj=logging_obj,
            )
            logging_obj.record_native_bedrock_guardrail(initial_response)

        return await self._finalize_anthropic_messages_response(
            initial_response=initial_response,
            model=model,
            messages=messages,
            anthropic_messages_provider_config=anthropic_messages_provider_config,
            anthropic_messages_optional_request_params=request_params,
            logging_obj=logging_obj,
            custom_llm_provider=custom_llm_provider,
            kwargs=kwargs_for_agentic,
        )

    async def _finalize_anthropic_messages_response(
        self,
        *,
        initial_response: AnthropicMessagesResponse,
        model: str,
        messages: list[dict[str, object]],
        anthropic_messages_provider_config: BaseAnthropicMessagesConfig,
        anthropic_messages_optional_request_params: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str,
        kwargs: dict[str, object],
    ) -> AnthropicMessagesResponse | AsyncIterator:
        final_response: Final = await self._call_agentic_completion_hooks(
            response=initial_response,
            model=model,
            messages=messages,
            anthropic_messages_provider_config=anthropic_messages_provider_config,
            anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
            logging_obj=logging_obj,
            stream=False,
            custom_llm_provider=custom_llm_provider,
            kwargs=kwargs,
        )

        return self._maybe_wrap_in_fake_stream(
            final_response if final_response is not None else initial_response,
            logging_obj,
            "anthropic_messages",
        )

    def anthropic_messages_handler(
        self,
        model: str,
        messages: list[dict[str, object]],
        anthropic_messages_provider_config: BaseAnthropicMessagesConfig,
        anthropic_messages_optional_request_params: dict[str, object],
        custom_llm_provider: str,
        _is_async: bool,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        stream: bool | None = False,
        kwargs: dict[str, object] | None = None,
    ) -> AnthropicMessagesResponse | Coroutine[object, object, AnthropicMessagesResponse | AsyncIterator[bytes]]:
        """
        LLM HTTP Handler for Anthropic Messages
        """
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_anthropic_messages_handler(
                model=model,
                messages=messages,
                anthropic_messages_provider_config=anthropic_messages_provider_config,
                anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                api_key=api_key,
                api_base=api_base,
                stream=stream,
                kwargs=kwargs,
            )
        raise ValueError("anthropic_messages_handler is not implemented for sync calls")

    def _run_sync_responses_pre_call_deployment_hook(
        self,
        *,
        model: str,
        input: str | ResponseInputParam,
        custom_llm_provider: str,
        response_api_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
    ) -> tuple[
        str,
        str | ResponseInputParam,
        str,
        dict[str, object],
        GenericLiteLLMParams,
    ]:
        if not _has_pre_call_deployment_hook(logging_obj) and not _has_v2_deployment_hook():
            return (
                model,
                input,
                custom_llm_provider,
                response_api_optional_request_params,
                litellm_params,
            )

        modified_kwargs: Final = _run_responses_deployment_hook(
            model=model,
            request_input=input,
            custom_llm_provider=custom_llm_provider,
            optional_params=response_api_optional_request_params,
            litellm_params=litellm_params,
        )
        if modified_kwargs is None:
            return (
                model,
                input,
                custom_llm_provider,
                response_api_optional_request_params,
                litellm_params,
            )

        optional_param_names: Final = _responses_api_optional_request_param_names()
        updated_response_params: Final = {
            **{key: value for key, value in response_api_optional_request_params.items() if key in modified_kwargs},
            **{key: value for key, value in modified_kwargs.items() if key in optional_param_names},
        }
        current_litellm_params: Final[Mapping[str, object]] = dict(litellm_params)
        updated_litellm_params: Final = GenericLiteLLMParams(
            **{
                **{key: value for key, value in current_litellm_params.items() if key in modified_kwargs},
                **{
                    key: value
                    for key, value in modified_kwargs.items()
                    if key not in optional_param_names and key not in {"model", "input", "custom_llm_provider"}
                },
            }
        )
        return (
            str(modified_kwargs["model"]) if "model" in modified_kwargs else model,
            cast(
                str | ResponseInputParam,
                modified_kwargs["input"] if "input" in modified_kwargs else input,
            ),
            (
                str(modified_kwargs["custom_llm_provider"])
                if "custom_llm_provider" in modified_kwargs
                else custom_llm_provider
            ),
            updated_response_params,
            updated_litellm_params,
        )

    def response_api_handler(
        self,
        model: str,
        input: str | ResponseInputParam,
        responses_api_provider_config: BaseResponsesAPIConfig,
        response_api_optional_request_params: dict[str, Any],
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> (
        ResponsesAPIResponse
        | BaseResponsesAPIStreamingIterator
        | Coroutine[object, object, ResponsesAPIResponse | BaseResponsesAPIStreamingIterator]
    ):
        """
        Handles responses API requests.
        When _is_async=True, returns a coroutine instead of making the call directly.

        Keeps the pre-transform request context for streaming so post-call hooks/metadata
        (added for Responses API parity with chat) receive the original params instead of
        the provider-shaped body that caused them to be skipped before.
        """

        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_response_api_handler(
                model=model,
                input=input,
                responses_api_provider_config=responses_api_provider_config,
                response_api_optional_request_params=response_api_optional_request_params,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                fake_stream=fake_stream,
                litellm_metadata=litellm_metadata,
                shared_session=shared_session,
            )

        (
            model,
            input,
            custom_llm_provider,
            response_api_optional_request_params,
            litellm_params,
        ) = self._run_sync_responses_pre_call_deployment_hook(
            model=model,
            input=input,
            custom_llm_provider=custom_llm_provider,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
        )
        send: Final = partial(
            self._sync_response_api_request,
            model=model,
            responses_api_provider_config=responses_api_provider_config,
            response_api_optional_request_params=response_api_optional_request_params,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout,
            client=client,
            fake_stream=fake_stream,
            litellm_metadata=litellm_metadata,
        )
        try:
            return send(input=input)
        except BaseLLMException as error:
            retry_input: Final = _input_without_rejected_reasoning(input, error, custom_llm_provider, model)
            if retry_input is None:
                raise
            _record_rejected_reasoning_recovery(logging_obj, error, model=model)
            with logging_obj.preserving_original_request_for_replay():
                return send(input=retry_input)

    def _sync_response_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        responses_api_provider_config: BaseResponsesAPIConfig,
        response_api_optional_request_params: dict[str, Any],  # mutable-ok: callees take this same dict
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: Mapping[str, object] | None,
        extra_body: Mapping[str, object] | None,
        timeout: float | httpx.Timeout | None,
        client: HTTPHandler | AsyncHTTPHandler | None,
        fake_stream: bool,
        litellm_metadata: dict[str, object] | None,  # mutable-ok: callees take this same dict
    ) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        provider_headers: Final[dict[str, str]] = (  # mutable-ok: provider configs return a header dict
            responses_api_provider_config.validate_environment(
                headers=(
                    _client_request_headers(response_api_optional_request_params, extra_headers)
                    if custom_llm_provider == "chatgpt"
                    else response_api_optional_request_params.get("extra_headers", {}) or {}
                ),
                model=model,
                litellm_params=litellm_params,
            )
        )
        headers = responses_api_provider_config.pin_provider_owned_headers(  # rebind-ok: validation replaces the method's incoming headers
            _merge_headers_case_insensitive(
                provider_headers, extra_headers if custom_llm_provider != "chatgpt" else None
            ),
            litellm_params,
        )

        # Check if streaming is requested
        stream = _requested_stream(response_api_optional_request_params)
        caller_requested_stream: Final = bool(stream or (extra_body or {}).get("stream"))

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        data = responses_api_provider_config.transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        data = BaseResponsesAPIConfig.normalize_responses_api_request_dict(data)

        if extra_body:
            data.update(
                responses_api_provider_config.transform_extra_body(
                    extra_body=extra_body, request=data, model=model, litellm_params=litellm_params
                )
            )
        data.update(_bridged_chat_request_fields(data, logging_obj))
        data.update(_stamped_messages_responses_identity(responses_api_provider_config, model, data))
        stream = bool(stream or data.get("stream"))

        # Preserve the OpenAI-style request context (not sent to the provider) for streaming
        # hooks/metadata; the streaming iterator now consumes this to run deployment hooks
        # with the same info as chat, including litellm_params.
        request_context: Final[dict[str, object]] = {"input": input}
        try:
            request_context.update(response_api_optional_request_params)
        except Exception:
            pass
        # Needed by streaming callbacks/metadata helpers to reconstruct api_base/model_id
        # but never included in the outbound provider payload.
        request_context["litellm_params"] = dict(litellm_params)

        is_stream_request: Final = bool(stream)
        if is_stream_request and fake_stream is True:
            stream, data = self._prepare_fake_stream_request(
                stream=stream,
                data=data,
                fake_stream=fake_stream,
            )

        # Sign after the body is final (post-transform/normalize/extra_body and post
        # fake-stream prep) so signed bytes match what we send. No-op for providers
        # that inherit the default sign_request.
        headers, signed_body = responses_api_provider_config.sign_request(
            headers=headers,
            optional_params=dict(litellm_params),
            request_data=data,
            api_base=api_base,
            api_key=litellm_params.api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )
        body_kwargs: Final = _signed_body_kwargs(signed_body=signed_body, data=data)

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        replay_as_stream: Final = partial(
            MockResponsesAPIStreamingIterator,
            model=model,
            logging_obj=logging_obj,
            responses_api_provider_config=responses_api_provider_config,
            litellm_metadata=litellm_metadata,
            custom_llm_provider=custom_llm_provider,
            request_data=request_context,
            call_type=CallTypes.responses.value,
        )

        try:
            if is_stream_request:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    timeout=timeout or _timeout_param(response_api_optional_request_params),
                    stream=stream,
                    **body_kwargs,
                )
                if caller_requested_stream:
                    if fake_stream is True:
                        return replay_as_stream(response=response)
                    if not (
                        responses_api_provider_config.may_answer_stream_with_json()
                        and _is_sized_json_body(response)
                        and _is_json_document(response.read())
                    ):
                        return SyncResponsesAPIStreamingIterator(
                            response=response,
                            model=model,
                            logging_obj=logging_obj,
                            responses_api_provider_config=responses_api_provider_config,
                            litellm_metadata=litellm_metadata,
                            custom_llm_provider=custom_llm_provider,
                            request_data=request_context,
                            call_type=CallTypes.responses.value,
                        )
                response.read()
            else:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    timeout=timeout or _timeout_param(response_api_optional_request_params),
                    **body_kwargs,
                )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        if is_stream_request and caller_requested_stream:
            return replay_as_stream(response=response)

        initial_response: Final = responses_api_provider_config.transform_response_api_response(
            model=model,
            raw_response=response,
            logging_obj=logging_obj,
        )

        if self._has_agentic_completion_hook(logging_obj):
            agentic_kwargs: Final = dict(litellm_params)
            final_response: Final = run_async_function(
                self._call_agentic_completion_hooks,
                response=initial_response,
                model=model,
                messages=(input if isinstance(input, list) else [{"role": "user", "content": input}]),
                anthropic_messages_provider_config=responses_api_provider_config,
                anthropic_messages_optional_request_params=response_api_optional_request_params,
                logging_obj=logging_obj,
                stream=False,
                custom_llm_provider=custom_llm_provider,
                kwargs=agentic_kwargs,
                api_surface="responses",
            )
            result: Final = final_response if final_response is not None else initial_response
            if converted_stream_requested(agentic_kwargs) and not agentic_kwargs.get("_agentic_loop_depth"):
                return replay_as_stream(response=self._completed_result_as_raw_response(result))
            return result

        return initial_response

    async def async_response_api_handler(
        self,
        model: str,
        input: str | ResponseInputParam,
        responses_api_provider_config: BaseResponsesAPIConfig,
        response_api_optional_request_params: dict,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
        """
        Async version of the responses API handler.
        Uses async HTTP client to make requests.
        """
        send: Final = partial(
            self._async_response_api_request,
            model=model,
            responses_api_provider_config=responses_api_provider_config,
            response_api_optional_request_params=response_api_optional_request_params,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout,
            client=client,
            fake_stream=fake_stream,
            litellm_metadata=litellm_metadata,
            shared_session=shared_session,
        )
        try:
            return await send(input=input)
        except BaseLLMException as error:
            retry_input: Final = _input_without_rejected_reasoning(input, error, custom_llm_provider, model)
            if retry_input is None:
                raise
            _record_rejected_reasoning_recovery(logging_obj, error, model=model)
            with logging_obj.preserving_original_request_for_replay():
                return await send(input=retry_input)

    async def _async_response_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        responses_api_provider_config: BaseResponsesAPIConfig,
        response_api_optional_request_params: dict[str, Any],  # mutable-ok: callees take this same dict
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: Mapping[str, object] | None,
        extra_body: Mapping[str, object] | None,
        timeout: float | httpx.Timeout | None,
        client: HTTPHandler | AsyncHTTPHandler | None,
        fake_stream: bool,
        litellm_metadata: dict[str, object] | None,  # mutable-ok: callees take this same dict
        shared_session: Optional["ClientSession"],
    ) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            verbose_logger.debug(
                "Creating HTTP client for responses API with shared_session: %s",
                id(shared_session) if shared_session else None,
            )
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        provider_headers: Final[dict[str, str]] = (  # mutable-ok: provider configs return a header dict
            await asyncio.to_thread(
                responses_api_provider_config.validate_environment,
                headers=(
                    _client_request_headers(response_api_optional_request_params, extra_headers)
                    if custom_llm_provider == "chatgpt"
                    else response_api_optional_request_params.get("extra_headers", {}) or {}
                ),
                model=model,
                litellm_params=litellm_params,
            )
        )
        validated_headers: Final = responses_api_provider_config.pin_provider_owned_headers(
            _merge_headers_case_insensitive(
                provider_headers, extra_headers if custom_llm_provider != "chatgpt" else None
            ),
            litellm_params,
        )

        # Check if streaming is requested
        stream = response_api_optional_request_params.get("stream", False)
        caller_requested_stream: Final = bool(stream or (extra_body or {}).get("stream"))

        api_base: Final = await run_off_loop_if_aws(
            responses_api_provider_config,
            responses_api_provider_config.get_complete_url,
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        data = await responses_api_provider_config.async_transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=validated_headers,
        )
        data = BaseResponsesAPIConfig.normalize_responses_api_request_dict(data)

        if extra_body:
            data.update(
                responses_api_provider_config.transform_extra_body(
                    extra_body=extra_body, request=data, model=model, litellm_params=litellm_params
                )
            )
        data.update(_bridged_chat_request_fields(data, logging_obj))
        data.update(_stamped_messages_responses_identity(responses_api_provider_config, model, data))
        stream = bool(stream or data.get("stream"))

        # Preserve the OpenAI-style request context (not sent to the provider) for streaming
        # hooks/metadata; the streaming iterator now consumes this to run deployment hooks
        # with the same info as chat, including litellm_params.
        request_context: Final[dict[str, object]] = {"input": input}
        try:
            request_context.update(response_api_optional_request_params)
        except Exception:
            pass
        # Needed by streaming callbacks/metadata helpers to reconstruct api_base/model_id
        # but never included in the outbound provider payload.
        request_context["litellm_params"] = dict(litellm_params)

        is_stream_request: Final = bool(stream)
        if is_stream_request and fake_stream is True:
            stream, data = self._prepare_fake_stream_request(
                stream=stream,
                data=data,
                fake_stream=fake_stream,
            )

        headers: dict[str, object]  # mutable-ok: the callee's own dict
        headers, signed_body = await run_off_loop_if_aws(
            responses_api_provider_config,
            responses_api_provider_config.sign_request,
            headers=validated_headers,
            optional_params=dict(litellm_params),
            request_data=data,
            api_base=api_base,
            api_key=litellm_params.api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )
        body_kwargs: Final = _signed_body_kwargs(signed_body=signed_body, data=data)

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        replay_as_stream: Final = partial(
            MockResponsesAPIStreamingIterator,
            model=model,
            logging_obj=logging_obj,
            responses_api_provider_config=responses_api_provider_config,
            litellm_metadata=litellm_metadata,
            custom_llm_provider=custom_llm_provider,
            request_data=request_context,
            call_type=CallTypes.responses.value,
        )

        try:
            if is_stream_request:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    timeout=timeout or float(response_api_optional_request_params.get("timeout", 0)),
                    stream=stream,
                    logging_obj=logging_obj,
                    **body_kwargs,
                )

                if caller_requested_stream:
                    if fake_stream is True:
                        return replay_as_stream(response=response)
                    if not (
                        responses_api_provider_config.may_answer_stream_with_json()
                        and _is_sized_json_body(response)
                        and _is_json_document(await response.aread())
                    ):
                        return ResponsesAPIStreamingIterator(
                            response=response,
                            model=model,
                            logging_obj=logging_obj,
                            responses_api_provider_config=responses_api_provider_config,
                            litellm_metadata=litellm_metadata,
                            custom_llm_provider=custom_llm_provider,
                            request_data=request_context,
                            call_type=CallTypes.responses.value,
                        )
                await response.aread()
            else:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    timeout=timeout or float(response_api_optional_request_params.get("timeout", 0)),
                    logging_obj=logging_obj,
                    **body_kwargs,
                )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        if is_stream_request and caller_requested_stream:
            return replay_as_stream(response=response)

        initial_response: Final = responses_api_provider_config.transform_response_api_response(
            model=model,
            raw_response=response,
            logging_obj=logging_obj,
        )

        agentic_kwargs: Final = dict(litellm_params)
        chat_completion_loop_follows: Final = bridged_from_chat_completion(agentic_kwargs)
        final_response: Final = await self._call_agentic_completion_hooks(
            response=initial_response,
            model=model,
            messages=(input if isinstance(input, list) else [{"role": "user", "content": input}]),  # pyright: ignore[reportArgumentType]  # pre-existing mismatch surfaced by the Router import; the hook accepts response input items at runtime
            anthropic_messages_provider_config=responses_api_provider_config,
            anthropic_messages_optional_request_params=response_api_optional_request_params,
            logging_obj=logging_obj,
            stream=False,
            custom_llm_provider=custom_llm_provider,
            kwargs=agentic_kwargs,
            api_surface="responses",
            skip_chat_completion_loops=chat_completion_loop_follows,
        )

        result: Final = final_response if final_response is not None else initial_response
        if (
            not chat_completion_loop_follows
            and converted_stream_requested(agentic_kwargs)
            and not agentic_kwargs.get("_agentic_loop_depth")
        ):
            return replay_billed_for_every_round(
                replay_as_stream(response=self._completed_result_as_raw_response(result)), result, logging_obj
            )
        return result

    async def async_delete_response_api_handler(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> DeleteResponseResult:
        """
        Async version of the delete response API handler.
        Uses async HTTP client to make requests.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            verbose_logger.debug(
                "Creating HTTP client for delete_response with shared_session: %s",
                id(shared_session) if shared_session else None,
            )
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            _stored_response_request_headers, responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, data = responses_api_provider_config.transform_delete_response_api_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        headers.setdefault("Content-Type", "application/json")

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        delete_kwargs: Final[_DeleteRequestKwargs] = {
            "url": url,
            "headers": await asyncio.to_thread(
                _stored_response_signed_headers,
                responses_api_provider_config,
                "DELETE",
                url,
                headers,
                litellm_params,
                None,
                data or None,
            ),
            "timeout": timeout,
        }
        if data:
            delete_kwargs["json"] = data

        try:
            response: Final = await async_httpx_client.delete(**delete_kwargs)

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        return responses_api_provider_config.transform_delete_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def delete_response_api_handler(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> DeleteResponseResult | Coroutine[object, object, DeleteResponseResult]:
        """
        Async version of the responses API handler.
        Uses async HTTP client to make requests.
        """
        if _is_async:
            return self.async_delete_response_api_handler(
                response_id=response_id,
                responses_api_provider_config=responses_api_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = _stored_response_request_headers(
            responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, data = responses_api_provider_config.transform_delete_response_api_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        headers.setdefault("Content-Type", "application/json")

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        delete_kwargs: Final[_DeleteRequestKwargs] = {
            "url": url,
            "headers": _stored_response_signed_headers(
                responses_api_provider_config, "DELETE", url, headers, litellm_params, json_body=data or None
            ),
            "timeout": timeout,
        }
        if data:
            delete_kwargs["json"] = data

        try:
            response: Final = sync_httpx_client.delete(**delete_kwargs)

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        return responses_api_provider_config.transform_delete_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def get_responses(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_query: Mapping[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        stream: bool = False,
        starting_after: int | None = None,
        litellm_metadata: Mapping[str, object] = MappingProxyType({}),
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> (
        ResponsesAPIResponse
        | SyncResponsesAPIStreamingIterator
        | Coroutine[object, object, ResponsesAPIResponse | ResponsesAPIStreamingIterator]
    ):
        """
        Get a response by ID
        Uses GET /v1/responses/{response_id} endpoint in the responses API
        """
        if _is_async:
            return self.async_get_responses(
                response_id=response_id,
                responses_api_provider_config=responses_api_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                stream=stream,
                starting_after=starting_after,
                litellm_metadata=litellm_metadata,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = _stored_response_request_headers(
            responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, data = responses_api_provider_config.transform_get_response_api_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )
        query: Final = {**data, **(extra_query or {}), **_stream_query_params(stream, starting_after)}

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": query,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(
                url=url,
                headers=_stored_response_signed_headers(
                    responses_api_provider_config, "GET", url, headers, litellm_params, query
                ),
                params=query,
                stream=stream,
                timeout=timeout if stream else None,
            )
            response.raise_for_status()
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        if stream and not _answered_json(response):
            return SyncResponsesAPIStreamingIterator(
                response=response,
                model="",
                logging_obj=logging_obj,
                responses_api_provider_config=responses_api_provider_config,
                litellm_metadata=dict(litellm_metadata),
                custom_llm_provider=custom_llm_provider,
                request_data={"litellm_params": dict(litellm_params)},
                replays_stored_stream=True,
            )

        if stream:
            response.read()
        return responses_api_provider_config.transform_get_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_get_responses(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_query: Mapping[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        stream: bool = False,
        starting_after: int | None = None,
        litellm_metadata: Mapping[str, object] = MappingProxyType({}),
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> ResponsesAPIResponse | ResponsesAPIStreamingIterator:
        """
        Async version of get_responses
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            verbose_logger.debug(
                "Creating HTTP client for get_responses with shared_session: %s",
                id(shared_session) if shared_session else None,
            )
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            _stored_response_request_headers, responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, data = responses_api_provider_config.transform_get_response_api_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )
        query: Final = {**data, **(extra_query or {}), **_stream_query_params(stream, starting_after)}

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": query,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(
                url=url,
                headers=await asyncio.to_thread(
                    _stored_response_signed_headers,
                    responses_api_provider_config,
                    "GET",
                    url,
                    headers,
                    litellm_params,
                    query,
                ),
                params=query,
                stream=stream,
                timeout=timeout if stream else None,
            )
            response.raise_for_status()
        except Exception as e:
            verbose_logger.debug("Error retrieving response: %s", e)
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        if stream and not _answered_json(response):
            return ResponsesAPIStreamingIterator(
                response=response,
                model="",
                logging_obj=logging_obj,
                responses_api_provider_config=responses_api_provider_config,
                litellm_metadata=dict(litellm_metadata),
                custom_llm_provider=custom_llm_provider,
                request_data={"litellm_params": dict(litellm_params)},
                replays_stored_stream=True,
            )

        if stream:
            await response.aread()
        return responses_api_provider_config.transform_get_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    #####################################################################
    ################ LIST RESPONSES INPUT ITEMS HANDLER ###########################
    #####################################################################
    def list_responses_input_items(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        after: str | None = None,
        before: str | None = None,
        include: list[str] | None = None,
        limit: int = 20,
        order: Literal["asc", "desc"] = "desc",
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> dict[str, object] | Coroutine[object, object, dict[str, object]]:
        if _is_async:
            return self.async_list_responses_input_items(
                response_id=response_id,
                responses_api_provider_config=responses_api_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                after=after,
                before=before,
                include=include,
                limit=limit,
                order=order,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = _stored_response_request_headers(
            responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, params = responses_api_provider_config.transform_list_input_items_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            after=after,
            before=before,
            include=include,
            limit=limit,
            order=order,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=params, timeout=timeout)
            response.raise_for_status()
        except Exception as e:
            raise self._handle_error(e=e, provider_config=responses_api_provider_config)

        return responses_api_provider_config.transform_list_input_items_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_list_responses_input_items(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        after: str | None = None,
        before: str | None = None,
        include: list[str] | None = None,
        limit: int = 20,
        order: Literal["asc", "desc"] = "desc",
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> dict[str, object]:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            verbose_logger.debug(
                "Creating HTTP client for list_input_items with shared_session: %s",
                id(shared_session) if shared_session else None,
            )
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            _stored_response_request_headers, responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, params = responses_api_provider_config.transform_list_input_items_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            after=after,
            before=before,
            include=include,
            limit=limit,
            order=order,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=params, timeout=timeout)
            response.raise_for_status()
        except Exception as e:
            raise self._handle_error(e=e, provider_config=responses_api_provider_config)

        return responses_api_provider_config.transform_list_input_items_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def _extract_upload_url_from_response(
        self,
        response: httpx.Response,
        upload_url_location: str,
        upload_url_key: str = "upload_url",
    ) -> tuple[object, Mapping[str, object] | None]:
        """
        Extract upload URL from initial file creation response.

        Args:
            response: HTTP response from initial file creation request
            upload_url_location: Where to find URL ('headers' or 'body')
            upload_url_key: Key name for URL in response body (default: 'upload_url')

        Returns:
            Tuple of (upload_url, response_data)
            - upload_url: The extracted upload URL, or None if not found
            - response_data: Parsed response body (for 'body' location), or None
        """
        if upload_url_location == "headers":
            # Google Cloud Storage style - URL in X-Goog-Upload-URL header
            return header_value(response.headers, "X-Goog-Upload-URL"), None
        else:
            # Response body style (e.g., Manus, S3 presigned URLs)
            try:
                response_data: Final = as_str_mapping(_DECODED_JSON.validate_python(response.json()))
                if response_data is None:
                    return None, None
                upload_url: Final = response_data.get(upload_url_key)
                return upload_url, response_data if upload_url else None
            except Exception:
                return None, None

    def create_file(
        self,
        create_file_data: CreateFileRequest,
        litellm_params: dict[str, object],
        provider_config: BaseFilesConfig,
        headers: dict[str, str],  # mutable-ok: dict-typed callees take it
        api_base: str | None,
        api_key: str | None,
        logging_obj: LiteLLMLoggingObj,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> OpenAIFileObject | Coroutine[object, object, OpenAIFileObject]:
        """
        Creates a file using Gemini's two-step upload process
        """
        if _is_async:
            return self._avalidate_and_create_file(
                create_file_data=create_file_data,
                litellm_params=litellm_params,
                provider_config=provider_config,
                headers=headers,
                api_base=api_base,
                api_key=api_key,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
            )

        # get config from model, custom llm provider
        headers = provider_config.validate_environment(
            api_key=api_key,
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        api_base = provider_config.get_complete_file_url(
            api_base=api_base,
            api_key=api_key,
            model="",
            optional_params={},
            litellm_params=litellm_params,
            data=create_file_data,
        )
        if api_base is None:
            raise ValueError("api_base is required for create_file")

        # Get the transformed request data for both steps
        transformed_request = provider_config.transform_create_file_request(
            model="",
            create_file_data=create_file_data,
            litellm_params=litellm_params,
            optional_params={},
        )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        if isinstance(transformed_request, dict) and "initial_request" in transformed_request:
            # Handle two-step uploads (TwoStepFileUploadConfig)
            # Used by providers like Manus, Google Cloud Storage
            try:
                # Step 1: Initial request to get upload URL
                initial_response: Final = sync_httpx_client.post(
                    url=api_base,
                    headers={
                        **headers,
                        **transformed_request["initial_request"]["headers"],
                    },
                    data=json.dumps(transformed_request["initial_request"]["data"]),
                    timeout=timeout,
                )

                # Extract upload URL from response
                (
                    upload_url,
                    initial_response_data,
                ) = self._extract_upload_url_from_response(
                    response=initial_response,
                    upload_url_location=transformed_request.get("upload_url_location", "headers"),
                    upload_url_key=transformed_request.get("upload_url_key", "upload_url"),
                )

                if not upload_url:
                    raise ValueError("Failed to get upload URL from initial request")

                # Step 2: Upload the actual file
                upload_response = _send_sync_upload(
                    sync_httpx_client, transformed_request["upload_request"], upload_url, timeout
                )

                # Store initial response for transformation
                if initial_response_data:
                    litellm_params["initial_file_response"] = initial_response_data
            except Exception as e:
                raise self._handle_error(
                    e=e,
                    provider_config=provider_config,
                )
        elif (
            isinstance(transformed_request, dict)
            and "method" in transformed_request
            and "initial_request" not in transformed_request
        ):
            # Handle pre-signed requests (e.g., from Bedrock S3 uploads)
            # Type narrowing: this is a plain dict, not TwoStepFileUploadConfig
            presigned_request: Final = cast(TwoStepFileUploadRequest, transformed_request)
            upload_response = _send_sync_presigned(sync_httpx_client, presigned_request, timeout)
        elif isinstance(transformed_request, dict) and "streaming_media_upload" in transformed_request:
            media_cfg: Final = cast(StreamingMediaUploadConfig, transformed_request["streaming_media_upload"])
            try:
                upload_response = self._upload_media(
                    client=sync_httpx_client,
                    url=api_base,
                    base_headers=headers,
                    body_stream=cast(BaseFileUploadStream, media_cfg["body_stream"]),
                    content_type=media_cfg.get("content_type") or "application/octet-stream",
                    timeout=timeout,
                )
            except Exception as e:
                verbose_logger.exception("Error creating file: %s", e)
                raise self._handle_error(e=e, provider_config=provider_config)
        elif isinstance(transformed_request, str) or isinstance(transformed_request, bytes):
            # Handle traditional file uploads
            # Ensure transformed_request is a string for httpx compatibility
            if isinstance(transformed_request, bytes):
                transformed_request = transformed_request.decode("utf-8")

            # Use the HTTP method specified by the provider config
            http_method: Final = provider_config.file_upload_http_method.upper()
            if http_method == "PUT":
                upload_response = sync_httpx_client.put(
                    url=api_base,
                    headers=headers,
                    data=transformed_request,
                    timeout=timeout,
                )
            else:  # Default to POST
                upload_response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=transformed_request,
                    timeout=timeout,
                )
        elif isinstance(transformed_request, dict) and "file" in transformed_request:
            # Handle multipart form-data uploads (e.g., Anthropic Files API)
            # The dict contains tuples suitable for httpx's `files` parameter
            file_request: Final = cast(dict[str, object], transformed_request)
            upload_response = sync_httpx_client.post(
                url=api_base,
                headers=headers,
                files=file_request,
                timeout=timeout,
            )
        else:
            raise ValueError(f"Unsupported transformed_request type: {type(transformed_request)}")

        # Store the upload URL in litellm_params for the transformation method
        # Honour the URL already set by transform_create_file_request (e.g. Bedrock pre-signed S3 uploads),
        # fall back to api_base for providers that do not set it.
        litellm_params_with_url: Final = dict(litellm_params)
        if "upload_url" not in litellm_params:
            litellm_params_with_url["upload_url"] = api_base

        return provider_config.transform_create_file_response(
            model=None,
            raw_response=upload_response,
            logging_obj=logging_obj,
            litellm_params=litellm_params_with_url,
        )

    async def _avalidate_and_create_file(
        self,
        *,
        create_file_data: CreateFileRequest,
        litellm_params: dict[str, object],  # mutable-ok: mirrors the create_file contract this dispatches for
        provider_config: BaseFilesConfig,
        headers: dict,  # mutable-ok: mirrors the create_file contract this dispatches for
        api_base: str | None,
        api_key: str | None,
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | AsyncHTTPHandler | None,
        timeout: float | httpx.Timeout | None,
    ) -> OpenAIFileObject:
        validated_headers: Final[dict[str, str]] = await _avalidate_files_environment(
            provider_config,
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
            api_key=api_key,
        )
        complete_api_base: Final = await run_off_loop_if_aws(
            provider_config,
            provider_config.get_complete_file_url,
            api_base=api_base,
            api_key=api_key,
            model="",
            optional_params={},
            litellm_params=litellm_params,
            data=create_file_data,
        )
        if not complete_api_base:
            raise ValueError("api_base is required for create_file")
        return await self.async_create_file(
            transformed_request=await run_off_loop_if_aws(
                provider_config,
                provider_config.transform_create_file_request,
                model="",
                create_file_data=create_file_data,
                litellm_params=litellm_params,
                optional_params={},
            ),
            litellm_params=litellm_params,
            provider_config=provider_config,
            headers=validated_headers,
            api_base=complete_api_base,
            logging_obj=logging_obj,
            client=client,
            timeout=timeout,
        )

    async def async_create_file(
        self,
        transformed_request: Union[bytes, str, dict, "TwoStepFileUploadConfig"],
        litellm_params: dict[str, object],
        provider_config: BaseFilesConfig,
        headers: dict[str, str],  # mutable-ok: dict-typed callees take it
        api_base: str,
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ):
        """
        Creates a file using Gemini's two-step upload process
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        else:
            async_httpx_client = client

        #########################################################
        # Debug Logging
        #########################################################
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                # A streaming upload config holds a reference to the (potentially
                # huge) upload payload; logging deep-copies additional_args, so log
                # a placeholder instead of re-materializing the payload.
                "complete_input_dict": (
                    "<streaming media upload>"
                    if isinstance(transformed_request, dict) and "streaming_media_upload" in transformed_request
                    else _mask_presigned_request_headers(transformed_request)
                ),
                "api_base": api_base,
                "headers": headers,
            },
        )

        if isinstance(transformed_request, dict) and "initial_request" in transformed_request:
            # Handle two-step uploads (TwoStepFileUploadConfig)
            # Used by providers like Manus, Google Cloud Storage
            try:
                # Step 1: Initial request to get upload URL
                initial_response: Final = await async_httpx_client.post(
                    url=api_base,
                    headers={
                        **headers,
                        **transformed_request["initial_request"]["headers"],
                    },
                    data=json.dumps(transformed_request["initial_request"]["data"]),
                    timeout=timeout,
                )

                # Extract upload URL from response
                (
                    upload_url,
                    initial_response_data,
                ) = self._extract_upload_url_from_response(
                    response=initial_response,
                    upload_url_location=transformed_request.get("upload_url_location", "headers"),
                    upload_url_key=transformed_request.get("upload_url_key", "upload_url"),
                )

                if not upload_url:
                    raise ValueError("Failed to get upload URL from initial request")

                # Step 2: Upload the actual file
                upload_response = await _send_async_upload(
                    async_httpx_client, transformed_request["upload_request"], upload_url, timeout
                )

                # Store initial response for transformation
                if initial_response_data:
                    litellm_params["initial_file_response"] = initial_response_data
            except Exception as e:
                verbose_logger.exception("Error creating file: %s", e)
                raise self._handle_error(
                    e=e,
                    provider_config=provider_config,
                )
        elif (
            isinstance(transformed_request, dict)
            and "method" in transformed_request
            and "initial_request" not in transformed_request
        ):
            # Handle pre-signed requests (e.g., from Bedrock S3 uploads)
            # Type narrowing: this is a plain dict, not TwoStepFileUploadConfig
            presigned_request: Final = cast(TwoStepFileUploadRequest, transformed_request)
            upload_response = await _send_async_presigned(async_httpx_client, presigned_request, timeout)
        elif isinstance(transformed_request, dict) and "streaming_media_upload" in transformed_request:
            media_cfg: Final = cast(StreamingMediaUploadConfig, transformed_request["streaming_media_upload"])
            try:
                upload_response = await self._aupload_media(
                    client=async_httpx_client,
                    url=api_base,
                    base_headers=headers,
                    body_stream=cast(BaseFileUploadStream, media_cfg["body_stream"]),
                    content_type=media_cfg.get("content_type") or "application/octet-stream",
                    timeout=timeout,
                )
            except Exception as e:
                verbose_logger.exception("Error creating file: %s", e)
                raise self._handle_error(e=e, provider_config=provider_config)
        elif isinstance(transformed_request, str) or isinstance(transformed_request, bytes):
            # Handle traditional file uploads
            # Note: transformed_request can be bytes (for binary files like PDFs)
            # or str (for text files like JSONL). httpx handles both correctly.
            # Use the HTTP method specified by the provider config
            http_method: Final = provider_config.file_upload_http_method.upper()
            if http_method == "PUT":
                upload_response = await async_httpx_client.put(
                    url=api_base,
                    headers=headers,
                    data=transformed_request,
                    timeout=timeout,
                )
            else:  # Default to POST
                upload_response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=transformed_request,
                    timeout=timeout,
                )
        elif isinstance(transformed_request, dict) and "file" in transformed_request:
            # Handle multipart form-data uploads (e.g., Anthropic Files API)
            # The dict contains tuples suitable for httpx's `files` parameter
            upload_response = await async_httpx_client.post(
                url=api_base,
                headers=headers,
                files=transformed_request,
                timeout=timeout,
            )
        else:
            raise ValueError(f"Unsupported transformed_request type: {type(transformed_request)}")

        return provider_config.transform_create_file_response(
            model=None,
            raw_response=upload_response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    # The fine-grained transform stream (one piece per JSONL row) is regrouped
    # into blocks of this size before upload, so the request yields a manageable
    # number of chunks; never more than one block is buffered.
    _MEDIA_UPLOAD_BLOCK_SIZE = 4 * 1024 * 1024

    @staticmethod
    def _iter_in_blocks(byte_iter: Iterator[bytes], block_size: int) -> Iterator[bytes]:
        buf: Final = bytearray()
        for piece in byte_iter:
            buf.extend(piece)
            while len(buf) >= block_size:
                yield bytes(buf[:block_size])
                del buf[:block_size]
        if buf:
            yield bytes(buf)

    def _check_media_upload_response(self, resp: httpx.Response) -> None:
        if resp.status_code not in (200, 201):
            resp.raise_for_status()
            raise ValueError(f"media upload: unexpected status {resp.status_code}")

    def _upload_media(
        self,
        *,
        client: HTTPHandler,
        url: str,
        base_headers: dict[str, str],
        body_stream: BaseFileUploadStream,
        content_type: str,
        timeout: float | httpx.Timeout | None,
    ) -> httpx.Response:
        headers: Final = {**base_headers, "Content-Type": content_type}
        kwargs: Final[_MediaUploadKwargs] = {
            "headers": headers,
            "content": self._iter_in_blocks(body_stream.iter_bytes(), self._MEDIA_UPLOAD_BLOCK_SIZE),
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        resp: Final = client.client.post(url, **kwargs)
        self._check_media_upload_response(resp)
        return resp

    async def _aupload_media(
        self,
        *,
        client: AsyncHTTPHandler,
        url: str,
        base_headers: dict[str, str],
        body_stream: BaseFileUploadStream,
        content_type: str,
        timeout: float | httpx.Timeout | None,
    ) -> httpx.Response:
        """Stream the transformed body straight to a single media upload. Each
        block is produced on a worker thread (the transform never runs on the
        event loop) and sent with chunked transfer-encoding, so the body is
        neither buffered in memory nor staged to disk, and the upload is one
        continuous request rather than the many sequential round-trips of the
        resumable path that overran client/LB timeouts."""
        headers: Final = {**base_headers, "Content-Type": content_type}
        block_iter: Final = iter(self._iter_in_blocks(body_stream.iter_bytes(), self._MEDIA_UPLOAD_BLOCK_SIZE))
        done: Final = object()

        async def _abody() -> AsyncIterator[bytes]:
            while True:
                block = await asyncio.to_thread(next, block_iter, done)
                if block is done:
                    break
                yield cast(bytes, block)

        kwargs: Final[_MediaUploadKwargs] = {"headers": headers, "content": _abody()}
        if timeout is not None:
            kwargs["timeout"] = timeout
        resp: Final = await client.client.post(url, **kwargs)
        await resp.aread()
        self._check_media_upload_response(resp)
        return resp

    def create_batch(
        self,
        create_batch_data: "CreateBatchRequest",
        litellm_params: dict[str, object],
        provider_config: "BaseBatchesConfig",
        headers: dict[str, str],  # mutable-ok: dict-typed callees take it
        api_base: str | None,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        _is_async: bool = False,
        client: Union["HTTPHandler", "AsyncHTTPHandler"] | None = None,
        timeout: float | httpx.Timeout | None = None,
        model: str | None = None,
    ) -> Union["LiteLLMBatch", Coroutine[object, object, "LiteLLMBatch"]]:
        """
        Creates a batch using provider-specific batch creation process
        """
        # get config from model, custom llm provider
        if model is None:
            raise ValueError("model is required for create_batch")

        if _is_async:
            return self._avalidate_and_create_batch(
                create_batch_data=create_batch_data,
                litellm_params=litellm_params,
                provider_config=provider_config,
                headers=headers,
                api_base=api_base,
                api_key=api_key,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
                model=model,
            )

        headers = provider_config.validate_environment(
            api_key=api_key,
            headers=headers,
            model=model,
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        api_base = provider_config.get_complete_batch_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params={},
            litellm_params=litellm_params,
            data=create_batch_data,
        )
        if api_base is None:
            raise ValueError("api_base is required for create_batch")

        # Get the transformed request data
        transformed_request: Final = provider_config.transform_create_batch_request(
            model=model,
            create_batch_data=create_batch_data,
            litellm_params=litellm_params,
            optional_params={},
        )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        try:
            if isinstance(transformed_request, dict) and "method" in transformed_request:
                # Handle pre-signed requests (e.g., from Bedrock with AWS auth)
                batch_response = _send_sync_presigned(sync_httpx_client, transformed_request, timeout)
            elif isinstance(transformed_request, dict):
                # For other providers that use JSON requests
                batch_response = sync_httpx_client.post(
                    url=api_base,
                    headers={**headers, "Content-Type": "application/json"},
                    json=transformed_request,
                    timeout=timeout,
                )
            else:
                # Handle other request types if needed
                batch_response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=transformed_request,
                    timeout=timeout,
                )
        except Exception as e:
            verbose_logger.exception("Error creating batch: %s", e)
            raise self._handle_error(
                e=e,
                provider_config=provider_config,
            )

        # Store original request for response transformation
        litellm_params_with_request: Final = {
            **litellm_params,
            "original_batch_request": create_batch_data,
        }

        return provider_config.transform_create_batch_response(
            model=model,
            raw_response=batch_response,
            logging_obj=logging_obj,
            litellm_params=litellm_params_with_request,
        )

    def retrieve_batch(
        self,
        batch_id: str,
        litellm_params: dict[str, object],
        provider_config: "BaseBatchesConfig",
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        api_base: str | None,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        _is_async: bool = False,
        client: Union["HTTPHandler", "AsyncHTTPHandler"] | None = None,
        timeout: float | httpx.Timeout | None = None,
        model: str | None = None,
    ) -> Union["LiteLLMBatch", Coroutine[object, object, "LiteLLMBatch"]]:
        """
        Retrieve a batch using provider-specific configuration.
        """
        # Transform the request using provider config
        transformed_request: Final = provider_config.transform_retrieve_batch_request(
            batch_id=batch_id,
            optional_params=litellm_params,
            litellm_params=litellm_params,
        )

        if _is_async:
            return self.async_retrieve_batch(
                transformed_request=transformed_request,
                litellm_params=litellm_params,
                provider_config=provider_config,
                headers=headers,
                api_base=api_base,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
                batch_id=batch_id,
                model=model,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        try:
            if isinstance(transformed_request, dict) and "method" in transformed_request:
                # Handle pre-signed requests (e.g., from Bedrock with AWS auth)
                batch_response = _send_sync_retrieve(sync_httpx_client, transformed_request)
            elif isinstance(transformed_request, dict) and api_base:
                # For other providers that use JSON requests
                batch_response = sync_httpx_client.get(
                    url=api_base,
                    headers={**headers, "Content-Type": "application/json"},
                    params=transformed_request,
                )
            else:
                # Handle other request types if needed
                if not api_base:
                    raise ValueError("api_base is required for non-pre-signed requests")
                batch_response = sync_httpx_client.get(
                    url=api_base,
                    headers=headers,
                )
        except Exception as e:
            verbose_logger.exception("Error retrieving batch: %s", e)
            raise self._handle_error(
                e=e,
                provider_config=provider_config,
            )

        self._raise_for_provider_error_status(response=batch_response, provider_config=provider_config)
        return provider_config.transform_retrieve_batch_response(
            model=model,
            raw_response=batch_response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    async def _avalidate_and_create_batch(
        self,
        *,
        create_batch_data: "CreateBatchRequest",
        litellm_params: dict[str, object],  # mutable-ok: mirrors the create_batch contract this dispatches for
        provider_config: "BaseBatchesConfig",
        headers: dict,  # mutable-ok: mirrors the create_batch contract this dispatches for
        api_base: str | None,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        client: Union["HTTPHandler", "AsyncHTTPHandler"] | None,
        timeout: float | httpx.Timeout | None,
        model: str,
    ) -> "LiteLLMBatch":
        validated_headers: Final[dict[str, object]] = await _avalidate_files_environment(
            provider_config,
            headers=headers,
            model=model,
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
            api_key=api_key,
        )
        complete_api_base: Final = await run_off_loop_if_aws(
            provider_config,
            provider_config.get_complete_batch_url,
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params={},
            litellm_params=litellm_params,
            data=create_batch_data,
        )
        if not complete_api_base:
            raise ValueError("api_base is required for create_batch")
        return await self.async_create_batch(
            transformed_request=await run_off_loop_if_aws(
                provider_config,
                provider_config.transform_create_batch_request,
                model=model,
                create_batch_data=create_batch_data,
                litellm_params=litellm_params,
                optional_params={},
            ),
            litellm_params=litellm_params,
            provider_config=provider_config,
            headers=validated_headers,
            api_base=complete_api_base,
            logging_obj=logging_obj,
            client=client,
            timeout=timeout,
            create_batch_data=create_batch_data,
        )

    async def async_create_batch(
        self,
        transformed_request: bytes | str | dict[str, object],  # mutable-ok: dict-typed callees take it
        litellm_params: Mapping[str, object],
        provider_config: "BaseBatchesConfig",
        headers: dict[str, object],  # mutable-ok: dict-typed callees take it
        api_base: str,
        logging_obj: "LiteLLMLoggingObj",
        client: Union["HTTPHandler", "AsyncHTTPHandler"] | None = None,
        timeout: float | httpx.Timeout | None = None,
        create_batch_data: Optional["CreateBatchRequest"] = None,
        model: str | None = None,
    ):
        """
        Async version of create_batch
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        else:
            async_httpx_client = client

        #########################################################
        # Debug Logging
        #########################################################
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": _mask_presigned_request_headers(transformed_request),
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            if isinstance(transformed_request, dict) and "method" in transformed_request:
                # Handle pre-signed requests (e.g., from Bedrock with AWS auth)
                batch_response = await _send_async_presigned(async_httpx_client, transformed_request, timeout)
            elif isinstance(transformed_request, dict):
                # For other providers that use JSON requests
                batch_response = await async_httpx_client.post(
                    url=api_base,
                    headers={**headers, "Content-Type": "application/json"},
                    json=transformed_request,
                    timeout=timeout,
                )
            else:
                # Handle other request types if needed
                batch_response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=transformed_request,
                    timeout=timeout,
                )
        except Exception as e:
            verbose_logger.exception("Error creating batch: %s", e)
            raise self._handle_error(
                e=e,
                provider_config=provider_config,
            )

        # Store original request for response transformation (for async version)
        litellm_params_with_request: Final = {
            **litellm_params,
            "original_batch_request": create_batch_data or {},
        }

        return provider_config.transform_create_batch_response(
            model=model,
            raw_response=batch_response,
            logging_obj=logging_obj,
            litellm_params=litellm_params_with_request,
        )

    async def async_retrieve_batch(
        self,
        transformed_request: bytes | str | dict[str, object],  # mutable-ok: dict-typed callees take it
        litellm_params: dict[str, object],
        provider_config: "BaseBatchesConfig",
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        api_base: str | None,
        logging_obj: "LiteLLMLoggingObj",
        client: Union["HTTPHandler", "AsyncHTTPHandler"] | None = None,
        timeout: float | httpx.Timeout | None = None,
        batch_id: str | None = None,
        model: str | None = None,
    ):
        """
        Async version of retrieve_batch
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        else:
            async_httpx_client = client

        #########################################################
        # Debug Logging
        #########################################################
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": _mask_presigned_request_headers(transformed_request),
                "api_base": api_base,
                "headers": headers,
                "batch_id": batch_id,
            },
        )

        try:
            if isinstance(transformed_request, dict) and "method" in transformed_request:
                # Handle pre-signed requests (e.g., from Bedrock with AWS auth)
                batch_response = await _send_async_retrieve(async_httpx_client, transformed_request)
            elif isinstance(transformed_request, dict) and api_base:
                # For other providers that use JSON requests
                batch_response = await async_httpx_client.get(
                    url=api_base,
                    headers={**headers, "Content-Type": "application/json"},
                    params=transformed_request,
                )
            else:
                # Handle other request types if needed
                if not api_base:
                    raise ValueError("api_base is required for non-pre-signed requests")
                batch_response = await async_httpx_client.get(
                    url=api_base,
                    headers=headers,
                )
        except Exception as e:
            verbose_logger.exception("Error retrieving batch: %s", e)
            raise self._handle_error(
                e=e,
                provider_config=provider_config,
            )

        self._raise_for_provider_error_status(response=batch_response, provider_config=provider_config)
        return provider_config.transform_retrieve_batch_response(
            model=model,
            raw_response=batch_response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    def cancel_batch(
        self,
        batch_id: str,
        litellm_params: Mapping[str, object],
        provider_config: BaseBatchesCancelConfig,
        logging_obj: "LiteLLMLoggingObj",
        headers: Mapping[str, str],
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
        model: str | None = None,
    ) -> LiteLLMBatch | Coroutine[object, object, LiteLLMBatch]:
        request: Final = provider_config.transform_cancel_batch_request(
            batch_id=batch_id, litellm_params=litellm_params, headers=headers
        )
        if _is_async:
            return self.async_cancel_batch(
                request=request,
                litellm_params=litellm_params,
                provider_config=provider_config,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
                model=model,
            )
        read: Final = request.get("read")
        if read is not None:
            _raise_when_uncancellable(
                provider_config.transform_cancel_batch_response(
                    model=model,
                    raw_response=self._send_batch_http_request(
                        request=read,
                        provider_config=provider_config,
                        logging_obj=logging_obj,
                        client=client,
                        timeout=timeout,
                    ),
                    logging_obj=logging_obj,
                    litellm_params=litellm_params,
                ),
                provider_config,
            )
        cancel_response: Final = self._send_batch_http_request(
            request=request["cancel"],
            provider_config=provider_config,
            logging_obj=logging_obj,
            client=client,
            timeout=timeout,
        )
        if read is not None:
            return provider_config.transform_cancel_batch_response(
                model=model,
                raw_response=self._send_batch_http_request(
                    request=read,
                    provider_config=provider_config,
                    logging_obj=logging_obj,
                    client=client,
                    timeout=timeout,
                ),
                logging_obj=logging_obj,
                litellm_params=litellm_params,
            )
        return _raise_when_uncancellable(
            provider_config.transform_cancel_batch_response(
                model=model, raw_response=cancel_response, logging_obj=logging_obj, litellm_params=litellm_params
            ),
            provider_config,
        )

    async def async_cancel_batch(
        self,
        request: BatchCancelRequest,
        litellm_params: Mapping[str, object],
        provider_config: BaseBatchesCancelConfig,
        logging_obj: "LiteLLMLoggingObj",
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
        model: str | None = None,
    ) -> LiteLLMBatch:
        read: Final = request.get("read")
        if read is not None:
            _raise_when_uncancellable(
                provider_config.transform_cancel_batch_response(
                    model=model,
                    raw_response=await self._async_send_batch_http_request(
                        request=read,
                        provider_config=provider_config,
                        logging_obj=logging_obj,
                        client=client,
                        timeout=timeout,
                    ),
                    logging_obj=logging_obj,
                    litellm_params=litellm_params,
                ),
                provider_config,
            )
        cancel_response: Final = await self._async_send_batch_http_request(
            request=request["cancel"],
            provider_config=provider_config,
            logging_obj=logging_obj,
            client=client,
            timeout=timeout,
        )
        if read is not None:
            return provider_config.transform_cancel_batch_response(
                model=model,
                raw_response=await self._async_send_batch_http_request(
                    request=read,
                    provider_config=provider_config,
                    logging_obj=logging_obj,
                    client=client,
                    timeout=timeout,
                ),
                logging_obj=logging_obj,
                litellm_params=litellm_params,
            )
        return _raise_when_uncancellable(
            provider_config.transform_cancel_batch_response(
                model=model, raw_response=cancel_response, logging_obj=logging_obj, litellm_params=litellm_params
            ),
            provider_config,
        )

    def _send_batch_http_request(
        self,
        request: BatchHttpRequest,
        provider_config: BaseBatchesConfig,
        logging_obj: "LiteLLMLoggingObj",
        client: HTTPHandler | AsyncHTTPHandler | None,
        timeout: float | httpx.Timeout | None,
    ) -> httpx.Response:
        sync_httpx_client: Final = client if isinstance(client, HTTPHandler) else get_httpx_client()
        _log_batch_http_request(logging_obj, request)
        try:
            response: Final = (
                sync_httpx_client.get(  # pyright: ignore[reportUnknownMemberType]  # untyped
                    url=request["url"], headers=request["headers"], timeout=timeout
                )
                if request["method"] == "GET"
                else sync_httpx_client.post(  # pyright: ignore[reportUnknownMemberType]  # untyped
                    url=request["url"], headers=dict(request["headers"]), timeout=timeout
                )
            )
        except httpx.HTTPError as e:
            verbose_logger.exception("Error on batch request %s %s: %s", request["method"], request["url"], e)
            raise self._handle_error(e=e, provider_config=provider_config) from e
        self._raise_for_provider_error_status(response=response, provider_config=provider_config)
        return response

    async def _async_send_batch_http_request(
        self,
        request: BatchHttpRequest,
        provider_config: BaseBatchesConfig,
        logging_obj: "LiteLLMLoggingObj",
        client: HTTPHandler | AsyncHTTPHandler | None,
        timeout: float | httpx.Timeout | None,
    ) -> httpx.Response:
        async_httpx_client: Final = (
            client
            if isinstance(client, AsyncHTTPHandler)
            else get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        )
        _log_batch_http_request(logging_obj, request)
        try:
            response: Final = (
                await async_httpx_client.get(  # pyright: ignore[reportUnknownMemberType]  # untyped
                    url=request["url"], headers=dict(request["headers"]), timeout=timeout
                )
                if request["method"] == "GET"
                else await async_httpx_client.post(  # pyright: ignore[reportUnknownMemberType]  # untyped
                    url=request["url"], headers=dict(request["headers"]), timeout=timeout
                )
            )
        except httpx.HTTPError as e:
            verbose_logger.exception("Error on batch request %s %s: %s", request["method"], request["url"], e)
            raise self._handle_error(e=e, provider_config=provider_config) from e
        self._raise_for_provider_error_status(response=response, provider_config=provider_config)
        return response

    def cancel_response_api_handler(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> ResponsesAPIResponse | Coroutine[object, object, ResponsesAPIResponse]:
        """
        Async version of the responses API handler.
        Uses async HTTP client to make requests.
        """
        if _is_async:
            return self.async_cancel_response_api_handler(
                response_id=response_id,
                responses_api_provider_config=responses_api_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = _stored_response_request_headers(
            responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, data = responses_api_provider_config.transform_cancel_response_api_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=response_id,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(
                url=url,
                headers=_stored_response_signed_headers(
                    responses_api_provider_config, "POST", url, headers, litellm_params, json_body=data
                ),
                json=data,
                timeout=timeout,
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        return responses_api_provider_config.transform_cancel_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_cancel_response_api_handler(
        self,
        response_id: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> ResponsesAPIResponse:
        """
        Async version of the cancel response API handler.
        Uses async HTTP client to make requests.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            verbose_logger.debug(
                "Creating HTTP client for cancel_response with shared_session: %s",
                id(shared_session) if shared_session else None,
            )
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            _stored_response_request_headers, responses_api_provider_config, extra_headers, "None", litellm_params
        )

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url, data = responses_api_provider_config.transform_cancel_response_api_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=response_id,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.post(
                url=url,
                headers=await asyncio.to_thread(
                    _stored_response_signed_headers,
                    responses_api_provider_config,
                    "POST",
                    url,
                    headers,
                    litellm_params,
                    None,
                    data,
                ),
                json=data,
                timeout=timeout,
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        return responses_api_provider_config.transform_cancel_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def compact_response_api_handler(
        self,
        model: str,
        input: Union[str, "ResponseInputParam"],
        responses_api_provider_config: BaseResponsesAPIConfig,
        response_api_optional_request_params: dict,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> ResponsesAPIResponse | Coroutine[object, object, ResponsesAPIResponse]:
        """
        Handler for the compact responses API.
        """
        if _is_async:
            return self.async_compact_response_api_handler(
                model=model,
                input=input,
                responses_api_provider_config=responses_api_provider_config,
                response_api_optional_request_params=response_api_optional_request_params,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers = _stored_response_request_headers(responses_api_provider_config, extra_headers, model, litellm_params)

        api_base: Final = responses_api_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            data,
        ) = responses_api_provider_config.transform_compact_response_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )
        data = BaseResponsesAPIConfig.normalize_responses_api_request_dict(data)

        headers, signed_body = responses_api_provider_config.sign_request(
            headers=headers,
            optional_params=dict(litellm_params),
            request_data=data,
            api_base=url,
            api_key=litellm_params.api_key,
            model=model,
        )
        body_kwargs: Final = _signed_body_kwargs(signed_body=signed_body, data=data)

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, timeout=timeout, **body_kwargs)

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        return responses_api_provider_config.transform_compact_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_compact_response_api_handler(
        self,
        model: str,
        input: Union[str, "ResponseInputParam"],
        responses_api_provider_config: BaseResponsesAPIConfig,
        response_api_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> ResponsesAPIResponse:
        """
        Async version of the compact response API handler.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            verbose_logger.debug(
                "Creating HTTP client for compact_response with shared_session: %s",
                id(shared_session) if shared_session else None,
            )
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
                shared_session=shared_session,
            )
        else:
            async_httpx_client = client

        validated_headers: Final = await asyncio.to_thread(
            _stored_response_request_headers, responses_api_provider_config, extra_headers, model, litellm_params
        )

        api_base: Final = await run_off_loop_if_aws(
            responses_api_provider_config,
            responses_api_provider_config.get_complete_url,
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            data,
        ) = responses_api_provider_config.transform_compact_response_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=validated_headers,
        )
        data = BaseResponsesAPIConfig.normalize_responses_api_request_dict(data)

        headers: dict[str, object]  # mutable-ok: the callee's own dict
        headers, signed_body = await run_off_loop_if_aws(
            responses_api_provider_config,
            responses_api_provider_config.sign_request,
            headers=validated_headers,
            optional_params=dict(litellm_params),
            request_data=data,
            api_base=url,
            api_key=litellm_params.api_key,
            model=model,
        )
        body_kwargs: Final = _signed_body_kwargs(signed_body=signed_body, data=data)

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.post(url=url, headers=headers, timeout=timeout, **body_kwargs)

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=responses_api_provider_config,
            )

        return responses_api_provider_config.transform_compact_response_api_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def retrieve_file(
        self,
        file_id: str,
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        logging_obj: LiteLLMLoggingObj,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> OpenAIFileObject | Coroutine[object, object, OpenAIFileObject]:
        """
        Retrieve file metadata by ID
        """
        if _is_async:
            return self.async_retrieve_file(
                file_id=file_id,
                provider_config=provider_config,
                litellm_params=litellm_params,
                headers=headers,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        # Get URL and params from provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = provider_config.transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        # Validate environment and get headers
        headers = provider_config.validate_environment(
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "file_id": file_id,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        if not provider_config.is_retrieve_file_response_successful(response):
            self._raise_for_provider_error_status(response=response, provider_config=provider_config)
        return provider_config.transform_retrieve_file_response(
            raw_response=response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    async def async_retrieve_file(
        self,
        file_id: str,
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> OpenAIFileObject:
        """
        Async retrieve file metadata by ID
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        else:
            async_httpx_client = client

        # Get URL and params from provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = await run_off_loop_if_aws(
            provider_config,
            provider_config.transform_retrieve_file_request,
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        # Validate environment and get headers
        headers = await _avalidate_files_environment(
            provider_config,
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "file_id": file_id,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        if not provider_config.is_retrieve_file_response_successful(response):
            self._raise_for_provider_error_status(response=response, provider_config=provider_config)
        return provider_config.transform_retrieve_file_response(
            raw_response=response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    def delete_file(
        self,
        file_id: str,
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        logging_obj: LiteLLMLoggingObj,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Union["FileDeleted", Coroutine[object, object, "FileDeleted"]]:
        """
        Delete a file by ID
        """
        if _is_async:
            return self.async_delete_file(
                file_id=file_id,
                provider_config=provider_config,
                litellm_params=litellm_params,
                headers=headers,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        # Get URL and params from provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = provider_config.transform_delete_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        # Validate environment and get headers
        headers = provider_config.validate_environment(
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "file_id": file_id,
            },
        )

        try:
            response: Final = sync_httpx_client.delete(url=url, headers=headers, params=params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return provider_config.transform_delete_file_response(
            raw_response=response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    async def async_delete_file(
        self,
        file_id: str,
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> "FileDeleted":
        """
        Async delete a file by ID
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        else:
            async_httpx_client = client

        # Get URL and params from provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = await run_off_loop_if_aws(
            provider_config,
            provider_config.transform_delete_file_request,
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        # Validate environment and get headers
        headers = await _avalidate_files_environment(
            provider_config,
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "file_id": file_id,
            },
        )

        try:
            response: Final = await async_httpx_client.delete(url=url, headers=headers, params=params, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        return provider_config.transform_delete_file_response(
            raw_response=response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    def list_files(
        self,
        purpose: str | None,
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        logging_obj: LiteLLMLoggingObj,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> list[OpenAIFileObject] | Coroutine[object, object, list[OpenAIFileObject]]:
        """
        List all files
        """
        if _is_async:
            return self.async_list_files(
                purpose=purpose,
                provider_config=provider_config,
                litellm_params=litellm_params,
                headers=headers,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        # Get URL and params from provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = provider_config.transform_list_files_request(
            purpose=purpose,
            optional_params={},
            litellm_params=litellm_params,
        )

        # Validate environment and get headers
        headers = provider_config.validate_environment(
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "purpose": purpose,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=params, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=provider_config)
        files_per_page: Final = self._files_per_listing_page(
            response, provider_config, logging_obj, litellm_params, headers, sync_httpx_client, timeout
        )
        return [listed_file for page_files in files_per_page for listed_file in page_files]

    async def async_list_files(
        self,
        purpose: str | None,
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> list[OpenAIFileObject]:
        """
        Async list all files
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        else:
            async_httpx_client = client

        # Get URL and params from provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = await run_off_loop_if_aws(
            provider_config,
            provider_config.transform_list_files_request,
            purpose=purpose,
            optional_params={},
            litellm_params=litellm_params,
        )

        # Validate environment and get headers
        headers = await _avalidate_files_environment(
            provider_config,
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "purpose": purpose,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=params, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=provider_config)
        files_per_page: Final = self._files_per_async_listing_page(
            response, provider_config, logging_obj, litellm_params, headers, async_httpx_client, timeout
        )
        return [listed_file async for page_files in files_per_page for listed_file in page_files]

    def _files_per_listing_page(
        self,
        first_page: httpx.Response,
        provider_config: BaseFilesConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],  # mutable-ok: handed to the files contract, which types it as a dict
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        client: HTTPHandler,
        timeout: float | httpx.Timeout | None,
    ) -> Iterator[list[OpenAIFileObject]]:  # mutable-ok: each page arrives as the list the files contract returns
        latest_page = first_page  # rebind-ok: advances one page per loop turn
        listed_count = 0  # rebind-ok: grows per page so the listing stops at MAX_FILE_LIST_LIMIT, OpenAI's ceiling
        while True:
            page_files = provider_config.transform_list_files_response(
                raw_response=latest_page, logging_obj=logging_obj, litellm_params=litellm_params
            )
            yield page_files[: MAX_FILE_LIST_LIMIT - listed_count]
            listed_count += len(page_files)
            next_request = self._next_listing_request(latest_page, provider_config, litellm_params, listed_count)
            if next_request is None:
                return
            url, params = next_request
            next_headers = self._next_listing_page_headers(provider_config, headers, litellm_params)
            try:
                latest_page = client.get(url=url, headers=next_headers, params=params, timeout=timeout)
            except Exception as e:  # noqa: BLE001  # _handle_error maps every failure kind, like the first page's fetch
                raise self._handle_error(e=e, provider_config=provider_config)

    async def _files_per_async_listing_page(
        self,
        first_page: httpx.Response,
        provider_config: BaseFilesConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],  # mutable-ok: handed to the files contract, which types it as a dict
        headers: dict[str, str] | dict[str, object],  # mutable-ok: dict-typed callees take it
        client: AsyncHTTPHandler,
        timeout: float | httpx.Timeout | None,
    ) -> AsyncIterator[list[OpenAIFileObject]]:  # mutable-ok: each page arrives as the list the files contract returns
        latest_page = first_page  # rebind-ok: advances one page per loop turn
        listed_count = 0  # rebind-ok: grows per page so the listing stops at MAX_FILE_LIST_LIMIT, OpenAI's ceiling
        while True:
            page_files = provider_config.transform_list_files_response(
                raw_response=latest_page, logging_obj=logging_obj, litellm_params=litellm_params
            )
            yield page_files[: MAX_FILE_LIST_LIMIT - listed_count]
            listed_count += len(page_files)
            next_request = await run_off_loop_if_aws(
                provider_config, self._next_listing_request, latest_page, provider_config, litellm_params, listed_count
            )
            if next_request is None:
                return
            url, params = next_request
            next_headers = self._next_listing_page_headers(provider_config, headers, litellm_params)
            try:
                latest_page = await client.get(url=url, headers=next_headers, params=params, timeout=timeout)
            except Exception as e:  # noqa: BLE001  # _handle_error maps every failure kind, like the first page's fetch
                raise self._handle_error(e=e, provider_config=provider_config)

    def _next_listing_page_headers(
        self,
        provider_config: BaseFilesConfig,
        headers: dict[str, object],  # mutable-ok: handed to validate_environment, which types it as a dict
        litellm_params: dict,  # mutable-ok: handed to the files contract, which types it as a dict
    ) -> dict[str, object]:  # mutable-ok: validate_environment returns the header dict the files contract types
        return provider_config.validate_environment(
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

    def _next_listing_request(
        self,
        latest_page: httpx.Response,
        provider_config: BaseFilesConfig,
        litellm_params: dict[str, object],  # mutable-ok: handed to the files contract, which types it as a dict
        listed_count: int,
    ) -> tuple[str, dict[str, str]] | None:  # mutable-ok: the base files contract returns the query as a dict
        if listed_count >= MAX_FILE_LIST_LIMIT:
            return None
        return provider_config.transform_list_files_next_request(
            raw_response=latest_page, optional_params={}, litellm_params=litellm_params
        )

    def retrieve_file_content(
        self,
        file_content_request: "FileContentRequest",
        provider_config: BaseFilesConfig,
        litellm_params: dict[str, object],
        headers: dict,
        logging_obj: LiteLLMLoggingObj,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Union["HttpxBinaryResponseContent", Coroutine[object, object, "HttpxBinaryResponseContent"]]:
        """
        Retrieve file content by ID
        """
        if _is_async:
            return self.async_retrieve_file_content(
                file_content_request=file_content_request,
                provider_config=provider_config,
                litellm_params=litellm_params,
                headers=headers,
                logging_obj=logging_obj,
                client=client,
                timeout=timeout,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        prepared: Final = self._prepare_file_content_request(
            file_content_request=file_content_request,
            provider_config=provider_config,
            litellm_params=litellm_params,
            headers=headers,
            logging_obj=logging_obj,
        )

        try:
            response: Final = sync_httpx_client.get(url=prepared.url, headers=prepared.headers, params=prepared.params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=provider_config)

        return provider_config.transform_file_content_response(
            raw_response=response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    async def async_retrieve_file_content(
        self,
        file_content_request: "FileContentRequest",
        provider_config: BaseFilesConfig,
        litellm_params: dict[str, object],
        headers: dict,
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> "HttpxBinaryResponseContent":
        """
        Async retrieve file content by ID
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        else:
            async_httpx_client = client

        prepared: Final = await self._aprepare_file_content_request(
            file_content_request=file_content_request,
            provider_config=provider_config,
            litellm_params=litellm_params,
            headers=headers,
            logging_obj=logging_obj,
        )

        try:
            response: Final = await async_httpx_client.get(
                url=prepared.url, headers=prepared.headers, params=prepared.params
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=provider_config)

        return provider_config.transform_file_content_response(
            raw_response=response,
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    async def async_retrieve_file_content_streaming(
        self,
        file_content_request: "FileContentRequest",
        provider_config: BaseFilesConfig,
        litellm_params: dict[str, object],
        headers: dict,
        logging_obj: LiteLLMLoggingObj,
        chunk_size: int,
        client: AsyncHTTPHandler | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> FileContentStreamingResult:
        """
        Async retrieve file content by ID as a byte stream, without buffering the body.
        """
        async_httpx_client: Final = (
            client if client is not None else get_async_httpx_client(llm_provider=provider_config.custom_llm_provider)
        )

        prepared: Final = await self._aprepare_file_content_request(
            file_content_request=file_content_request,
            provider_config=provider_config,
            litellm_params=litellm_params,
            headers=headers,
            logging_obj=logging_obj,
        )

        request: Final = async_httpx_client.client.build_request(
            "GET",
            prepared.url,
            headers=prepared.headers,
            params=httpx.QueryParams(HTTPHandler.extract_query_params(prepared.url)).merge(prepared.params),
            timeout=USE_CLIENT_DEFAULT if timeout is None else httpx.Timeout(timeout),
        )
        try:
            response: Final = await async_httpx_client.client.send(request, stream=True)
        except Exception as e:  # noqa: BLE001  # _handle_error maps every failure kind, like the buffered fetch
            raise self._handle_error(e=e, provider_config=provider_config)

        anchor_handler_to(response, async_httpx_client)
        if httpx.codes.is_error(response.status_code):
            await response.aread()
            await response.aclose()
            self._raise_for_provider_error_status(response=response, provider_config=provider_config)

        return await provider_config.transform_file_content_stream(
            stream_iterator=aiter_bytes_then_close(response, chunk_size=chunk_size),
            headers=_decoded_body_headers(response),
            request_url=str(response.request.url),
            logging_obj=logging_obj,
            litellm_params=litellm_params,
        )

    @staticmethod
    def _prepare_file_content_request(
        file_content_request: "FileContentRequest",
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
    ) -> "_PreparedFileContentRequest":
        url, params = provider_config.transform_file_content_request(
            file_content_request=file_content_request,
            optional_params={},
            litellm_params=litellm_params,
        )
        request_headers: Final = provider_config.validate_environment(
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )
        return _logged_file_content_request(url, params, request_headers, file_content_request, logging_obj)

    @staticmethod
    async def _aprepare_file_content_request(
        file_content_request: "FileContentRequest",
        provider_config: BaseFilesConfig,
        litellm_params: dict,
        headers: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
    ) -> "_PreparedFileContentRequest":
        url, params = await run_off_loop_if_aws(
            provider_config,
            provider_config.transform_file_content_request,
            file_content_request=file_content_request,
            optional_params={},
            litellm_params=litellm_params,
        )
        request_headers: Final = await _avalidate_files_environment(
            provider_config,
            api_key=litellm_params.get("api_key"),
            headers=headers,
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )
        return _logged_file_content_request(url, params, request_headers, file_content_request, logging_obj)

    def _prepare_fake_stream_request(
        self,
        stream: bool,
        data: dict[str, object],
        fake_stream: bool,
    ) -> tuple[bool, dict[str, object]]:
        """
        Handles preparing a request when `fake_stream` is True.
        """
        if fake_stream is True:
            stream = False
            data.pop("stream", None)
            return stream, data
        return stream, data

    @staticmethod
    def _get_agentic_loop_settings(kwargs: dict) -> tuple[int, int, list[str]]:
        depth: Final = int(kwargs.get("_agentic_loop_depth", 0) or 0)
        configured: Final = validated_max_agentic_loops(
            kwargs.get("max_agentic_loops"), field="litellm_params.max_agentic_loops"
        )
        max_loops: Final = DEFAULT_MAX_AGENTIC_LOOPS if configured is None else configured
        fingerprints: Final = list(kwargs.get("_agentic_loop_fingerprints", []) or [])
        return depth, max_loops, fingerprints

    @staticmethod
    def _agentic_hook_kwargs(
        kwargs: Mapping[str, object], api_key: str | None, api_base: str | None
    ) -> dict[str, object]:
        """``api_key`` and ``api_base`` are named parameters of ``anthropic_messages`` rather than kwargs, so the
        follow-up call an agentic hook makes only reaches the same deployment if they are re-added here."""
        deployment_params: Final = {"api_key": api_key, "api_base": api_base}
        return {**kwargs, **{key: value for key, value in deployment_params.items() if value}}

    @staticmethod
    def _has_agentic_completion_hook(logging_obj: LiteLLMLoggingObj) -> bool:
        """
        True if any registered callback actually overrides
        ``async_should_run_agentic_loop`` (the gate every agentic hook goes
        through). The base ``CustomLogger`` implementation returns
        ``(False, {})``, so when nothing overrides it the agentic
        post-processing is a guaranteed no-op and the streaming wrapper that
        buffers + rebuilds the whole response from SSE just to call it can be
        skipped entirely.

        Function-identity comparison (not a leaf ``__dict__`` check) so an
        override inherited through any intermediate class is still detected --
        a false negative here would silently disable agentic features.

        String entries in ``litellm.callbacks`` (e.g. ``"datadog"``) are
        resolved to their ``CustomLogger`` instance via
        ``get_custom_logger_compatible_class`` -- same pattern as
        ``ProxyLogging._callback_capabilities`` -- so a string-registered
        agentic callback is detected too.
        """
        from litellm.integrations.custom_logger import CustomLogger

        base_func: Final = CustomLogger.async_should_run_agentic_loop
        for cb in _custom_logger_callbacks(logging_obj):
            cb_func = getattr(type(cb), "async_should_run_agentic_loop", base_func)
            if getattr(cb_func, "__func__", cb_func) is not getattr(base_func, "__func__", base_func):
                return True
        return False

    @staticmethod
    def _server_fulfilled_tools_in_request(logging_obj: LiteLLMLoggingObj, tools: object) -> frozenset[str]:
        """The request's tools that a registered callback fulfills server-side (e.g. ``headroom_retrieve``)."""
        if not isinstance(tools, list) or not tools:
            return frozenset()
        from litellm.litellm_core_utils.prompt_templates.factory import has_tool_with_name

        return frozenset(
            name
            for cb in _custom_logger_callbacks(logging_obj)
            for name in getattr(cb, "server_fulfilled_tool_names", frozenset())
            if has_tool_with_name(tools, name)
        )

    @staticmethod
    def _check_agentic_loop_safety(
        tool_calls: object,
        fingerprints: Sequence[str],
        depth: int,
        max_loops: int,
        model: str,
        answered_at_cap: bool = False,
    ) -> str:
        """
        Evaluate agentic-loop safety guards (fingerprint cycle / max depth).

        Raises AgenticLoopSafetyError on abort.  Returns the current fingerprint
        on success.

        These checks must not be swallowed by the per-callback ``except Exception``
        block that wraps callback dispatch — they are bounded-loop / cycle-break
        safety rails and must abort the agentic dispatch when they trip.
        """
        fingerprint: Final = BaseLLMHTTPHandler._fingerprint_agentic_tools(tool_calls)
        if fingerprint in fingerprints:
            raise AgenticLoopSafetyError("Agentic loop detected repeated tool-call fingerprint; aborting rerun")
        if depth > max_loops or (depth == max_loops and not answered_at_cap):
            raise AgenticLoopLimitError(f"Exceeded max_agentic_loops={max_loops} for model={model}")
        return fingerprint

    @staticmethod
    def _fingerprint_agentic_tools(tools: object) -> str:
        try:
            return json.dumps(tools, sort_keys=True, default=str)
        except Exception:
            return str(tools)

    @staticmethod
    def _is_refused_tool_use_block(block: object, refused_ids: frozenset[str], refused_names: frozenset[str]) -> bool:
        """
        Whether this response block belongs to a tool call the rail refused.

        An id settles it on its own, so a block carrying one is matched on the id
        alone and a client's own tool call survives even where it happens to
        share a name with a refused one. The name is only consulted for tool call
        shapes that arrive without an id.
        """
        return is_refused_item(block, "tool_use", "id", refused_ids, refused_names)

    @staticmethod
    def _can_replace_turn_with_terminal_response(stream: bool, api_surface: str) -> bool:
        """
        Whether a refused rerun can still be answered with a finalized turn.

        The messages and responses call sites pass ``stream=False``, because
        interception converts an intercepted stream to non-streaming before the
        loop runs and rebuilds the SSE stream from the finalized turn
        afterwards. ``AgenticStreamingIterator`` passes ``stream=True``, and
        that path keeps raising: its events are already on the wire, so a
        finalized turn would reach the client as a second message rather than
        as a replacement.
        """
        return not stream and api_surface in ("anthropic_messages", "responses")

    @staticmethod
    def _finalize_refused_agentic_response(response: object, tool_calls: object) -> object:
        """
        Turn the response into a terminal turn after a safety rail refused the rerun.

        The refused tool calls target tools LiteLLM injected on the client's
        behalf, so a client that never declared them cannot send back a matching
        ``tool_result``. Their blocks are dropped and a ``tool_use`` stop reason
        is closed out as ``end_turn``, which is what a provider-native web search
        turn returns once it stops calling tools.

        A ``tool_use`` block the client itself declared is left alone, and while
        one is still in the response the stop reason stays ``tool_use`` so the
        client knows to answer it.
        """
        if isinstance(response, ResponsesAPIResponse):
            return finalize_refused_responses_turn(response, tool_calls)
        if not isinstance(response, dict):
            return response

        refused_ids, refused_names = refused_tool_call_identifiers(tool_calls)
        finalized: Final = dict(response)
        content: Final = finalized.get("content")
        if isinstance(content, list):
            kept_blocks: Final = [
                block
                for block in content
                if not BaseLLMHTTPHandler._is_refused_tool_use_block(block, refused_ids, refused_names)
            ]
            finalized["content"] = kept_blocks
            client_tool_use_remains: Final = any(
                isinstance(block, dict) and block.get("type") == "tool_use" for block in kept_blocks
            )
            if not client_tool_use_remains and finalized.get("stop_reason") == "tool_use":
                finalized["stop_reason"] = "end_turn"
        return finalized

    async def _execute_anthropic_agentic_plan(
        self,
        plan: AgenticLoopPlan,
        model: str,
        messages: list[dict[str, object]],
        anthropic_messages_optional_request_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        kwargs: dict[str, object],
        depth: int,
        max_loops: int,
        fingerprints: Sequence[str],
        fingerprint: str,
        stream: bool = False,
        callback: Optional["CustomLogger"] = None,
    ) -> object:
        from litellm.anthropic_interface import messages as anthropic_messages

        patch: Final = plan.request_patch or AgenticLoopRequestPatch()
        if patch.messages is None:
            raise ValueError("Agentic loop plan missing patched messages")

        full_model_name = model
        if logging_obj is not None:
            agentic_view: Final[_AgenticLoopParamsView] = {
                "agentic_loop_params": logging_obj.model_call_details.get("agentic_loop_params", {})
            }
            full_model_name = agentic_view["agentic_loop_params"].get("model", model)

        optional_params: Final = dict(anthropic_messages_optional_request_params)
        optional_params.update(patch.optional_params)
        if patch.tools is not None:
            optional_params["tools"] = patch.tools

        max_tokens = patch.max_tokens
        if max_tokens is None:
            max_tokens = cast(int | None, optional_params.pop("max_tokens", None))
        else:
            optional_params.pop("max_tokens", None)
        if max_tokens is None:
            max_tokens = cast(int, kwargs.get("max_tokens", 1024))

        internal_keys: Final = {"litellm_logging_obj"}
        kwargs_for_followup: Final = {
            k: v
            for k, v in without_logging_record_ids_in_call_kwargs(kwargs).items()
            if not k.startswith("_websearch_interception")
            and not k.startswith("_compression_interception")
            and k not in internal_keys
            and k not in optional_params
        }
        kwargs_for_followup.update(without_logging_record_ids_in_call_kwargs(patch.kwargs))
        kwargs_for_followup["_agentic_loop_depth"] = depth + 1
        kwargs_for_followup["max_agentic_loops"] = max_loops
        kwargs_for_followup["_agentic_loop_fingerprints"] = [*fingerprints, fingerprint]

        response: Final[AnthropicMessagesResponse | AsyncIterator[object]] = await anthropic_messages.acreate(
            **{
                "max_tokens": max_tokens,
                "messages": patch.messages,
                "model": patch.model or full_model_name,
                "stream": stream,
                **optional_params,
                **kwargs_for_followup,
            }
        )
        logging_obj.record_served_agentic_follow_up()

        if callback is not None:
            try:
                return await callback.async_post_agentic_loop_response_hook(response=response, plan=plan, kwargs=kwargs)
            except Exception as e:
                _call_id: Final = getattr(logging_obj, "litellm_call_id", "unknown")
                verbose_logger.exception(
                    "LiteLLM.AgenticHookError: Exception in "
                    "async_post_agentic_loop_response_hook [call_id=%s model=%s]: %s",
                    _call_id,
                    model,
                    str(e),
                )

        return response

    async def _execute_responses_agentic_plan(
        self,
        plan: AgenticLoopPlan,
        model: str,
        response_api_optional_request_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        kwargs: dict[str, object],
        depth: int,
        max_loops: int,
        fingerprints: Sequence[str],
        fingerprint: str,
        callback: Optional["CustomLogger"] = None,
        first_round: object = None,
    ) -> object:
        patch: Final = plan.request_patch or AgenticLoopRequestPatch()
        if patch.messages is None:
            raise ValueError("Agentic loop plan missing patched responses input")

        optional_params = dict(response_api_optional_request_params)
        optional_params.update(patch.optional_params)
        if patch.tools is not None:
            optional_params["tools"] = patch.tools
        optional_params = {
            k: v
            for k, v in optional_params.items()
            if k != "stream" and k != "_code_interpreter_interception_converted_stream"
        }

        internal_keys: Final = {"litellm_logging_obj"}
        kwargs_for_followup: Final = build_agentic_followup_kwargs(
            request_kwargs=MappingProxyType(
                {
                    k: v
                    for k, v in kwargs.items()
                    if not is_interception_internal_key(k, prefixes=NON_CODE_INTERPRETER_INTERCEPTION_INTERNAL_PREFIXES)
                    and k != "_code_interpreter_interception_converted_stream"
                    and k not in internal_keys
                }
            ),
            patch_kwargs=patch.kwargs,
            request_params=frozenset((*optional_params, "model", "input")),
            depth=depth,
            max_loops=max_loops,
            fingerprints=fingerprints,
            fingerprint=fingerprint,
        )

        try:
            with internal_sub_call(logging_obj.litellm_call_id):
                response: Final[ResponsesAPIResponse | BaseResponsesAPIStreamingIterator] = await litellm.aresponses(
                    model=patch.model or model,
                    input=patch.messages,
                    **optional_params,
                    **kwargs_for_followup,
                )
            count_follow_up_provider_time(logging_obj, kwargs_for_followup)

            if callback is not None:
                try:
                    hooked: Final = await callback.async_post_agentic_loop_response_hook(
                        response=response, plan=plan, kwargs=kwargs
                    )
                except Exception as e:
                    _call_id: Final = getattr(logging_obj, "litellm_call_id", "unknown")
                    verbose_logger.exception(
                        "LiteLLM.AgenticHookError: Exception in "
                        "async_post_agentic_loop_response_hook [call_id=%s model=%s]: %s",
                        _call_id,
                        model,
                        str(e),
                    )
                else:
                    return billed_responses_follow_up(first_round, hooked, logging_obj, plan)

            return billed_responses_follow_up(first_round, response, logging_obj, plan)
        finally:
            if callback is not None:
                await self._run_agentic_loop_cleanup(
                    callback=callback,
                    plan=plan,
                    kwargs=kwargs,
                    logging_obj=logging_obj,
                    model=model,
                )

    @staticmethod
    async def _run_agentic_loop_cleanup(
        callback: "CustomLogger",
        plan: AgenticLoopPlan,
        kwargs: dict[str, object],
        logging_obj: "LiteLLMLoggingObj",
        model: str,
    ) -> None:
        try:
            await callback.async_agentic_loop_cleanup_hook(plan=plan, kwargs=kwargs)
        except Exception as e:
            _call_id: Final = getattr(logging_obj, "litellm_call_id", "unknown")
            verbose_logger.exception(
                "LiteLLM.AgenticHookError: Exception in async_agentic_loop_cleanup_hook [call_id=%s model=%s]: %s",
                _call_id,
                model,
                str(e),
            )

    @staticmethod
    def _completed_result_as_raw_response(result: ResponsesAPIResponse) -> httpx.Response:
        payload: Final = result.model_dump() if hasattr(result, "model_dump") else result
        return httpx.Response(status_code=200, json=payload)

    def _maybe_wrap_in_fake_stream(
        self,
        response: _ResponseT,
        logging_obj: Optional["LiteLLMLoggingObj"],
        api_surface: str,
    ) -> Union[_ResponseT, "FakeAnthropicMessagesStreamIterator"]:
        """
        If the original request was streaming but converted to non-streaming for
        WebSearch interception, wrap the dict response in a FakeAnthropicMessagesStreamIterator.

        The converted-stream flag is only ever set by anthropic-messages websearch
        interception, and the wrapper rebuilds an Anthropic SSE stream, so wrapping
        is gated on ``api_surface == "anthropic_messages"`` to leave other surfaces
        (e.g. the responses API) untouched.
        """
        if api_surface != "anthropic_messages":
            return response
        websearch_converted_stream: Final = (
            logging_obj.model_call_details.get("websearch_interception_converted_stream", False)
            if logging_obj is not None
            else False
        )
        if websearch_converted_stream and isinstance(response, dict):
            from typing import cast

            from litellm._logging import verbose_logger
            from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
                FakeAnthropicMessagesStreamIterator,
            )
            from litellm.types.llms.anthropic_messages.anthropic_response import (
                AnthropicMessagesResponse,
            )

            verbose_logger.debug(
                "WebSearchInterception: Agentic loop completed, converting non-streaming response to fake stream"
            )
            return FakeAnthropicMessagesStreamIterator(response=cast(AnthropicMessagesResponse, response))
        return response

    async def _call_agentic_completion_hooks(
        self,
        response: object,
        model: str,
        messages: list[dict[str, object]],
        anthropic_messages_provider_config: "BaseAnthropicMessagesConfig",
        anthropic_messages_optional_request_params: dict,
        logging_obj: "LiteLLMLoggingObj",
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict[str, object],
        api_surface: str = "anthropic_messages",
        skip_chat_completion_loops: bool = False,
    ) -> Any | None:
        """
        Call agentic completion hooks for all custom loggers (Anthropic Messages API).

        1. Call async_should_run_agentic_loop to check if agentic loop is needed
        2. If yes, call async_run_agentic_loop to execute the loop

        Returns the response from agentic loop, or None if no hook runs.
        """
        from litellm._logging import verbose_logger
        from litellm.integrations.custom_logger import CustomLogger

        callbacks: Final = litellm.callbacks + (logging_obj.dynamic_success_callbacks or [])
        tools: Final = anthropic_messages_optional_request_params.get("tools", [])
        depth, max_loops, fingerprints = self._get_agentic_loop_settings(kwargs=kwargs)

        hook_kwargs: Final = {
            **with_caller_tool_choice(
                _OPTIONAL_PARAMS.validate_python(kwargs),
                _OPTIONAL_PARAMS.validate_python(anthropic_messages_optional_request_params),
            ),
            "_agentic_loop_api_surface": api_surface,
        }

        for callback in callbacks:
            if not isinstance(callback, CustomLogger) or (
                skip_chat_completion_loops and runs_its_own_chat_completion_loop(callback)
            ):
                continue

            should_run: bool = False
            tool_calls: object = None
            try:
                # First: Check if agentic loop should run.  Wrap in try/except
                # to shield from buggy user callbacks — a callback crash should
                # not abort the whole request.
                (
                    should_run,
                    tool_calls,
                ) = await callback.async_should_run_agentic_loop(
                    response=response,
                    model=model,
                    messages=messages,
                    tools=tools,
                    stream=stream,
                    custom_llm_provider=custom_llm_provider,
                    kwargs=hook_kwargs,
                )
            except Exception as e:
                verbose_logger.exception(
                    "LiteLLM.AgenticHookError: Exception in async_should_run_agentic_loop [call_id=%s model=%s]: %s",
                    logging_obj.litellm_call_id,
                    model,
                    str(e),
                )
                continue

            if not should_run:
                continue

            # Safety guards must run OUTSIDE the callback try/except — they are
            # bounded-loop / cycle-break rails, not callback bugs.
            try:
                if holds_a_call_the_choice_excludes(
                    called_tool_names(response), hook_kwargs, (cb for cb in callbacks if isinstance(cb, CustomLogger))
                ):
                    raise AgenticLoopToolChoiceError(model)
                fingerprint = self._check_agentic_loop_safety(
                    tool_calls=tool_calls,
                    fingerprints=fingerprints,
                    depth=depth,
                    max_loops=max_loops,
                    model=model,
                    answered_at_cap=callback.answers_tool_calls_at_agentic_loop_cap(custom_llm_provider, api_surface),
                )
            except AgenticLoopSafetyError as e:
                if not self._can_replace_turn_with_terminal_response(stream, api_surface):
                    raise
                verbose_logger.warning("LiteLLM.AgenticLoopRefused: ending turn [rail=%s]", type(e).__name__)
                return self._maybe_wrap_in_fake_stream(
                    self._finalize_refused_agentic_response(
                        response=response,
                        tool_calls=await every_claimed_tool_call(
                            tool_calls,
                            (
                                other.async_should_run_agentic_loop(
                                    response=response,
                                    model=model,
                                    messages=messages,
                                    tools=tools,
                                    stream=stream,
                                    custom_llm_provider=custom_llm_provider,
                                    kwargs=hook_kwargs,
                                )
                                for other in callbacks
                                if isinstance(other, CustomLogger) and other is not callback
                            ),
                        ),
                    ),
                    logging_obj,
                    api_surface,
                )

            kwargs_with_provider = {**hook_kwargs, "custom_llm_provider": custom_llm_provider}
            build_plan_overridden = (
                callback.__class__.async_build_agentic_loop_plan is not CustomLogger.async_build_agentic_loop_plan
            )
            if not build_plan_overridden:
                agentic_result: object = _AGENTIC_HOOK_RESULT.validate_python(
                    await bill_first_round_on_failure(
                        callback.async_run_agentic_loop(
                            tools=tool_calls,
                            model=model,
                            messages=messages,
                            response=response,
                            anthropic_messages_provider_config=anthropic_messages_provider_config,
                            anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
                            logging_obj=logging_obj,
                            stream=stream,
                            kwargs=kwargs_with_provider,
                        ),
                        logging_obj=logging_obj,
                        response=response,
                        stream=stream,
                    )
                )
                return self._maybe_wrap_in_fake_stream(agentic_result, logging_obj, api_surface)

            plan = await bill_first_round_on_failure(
                callback.async_build_agentic_loop_plan(
                    tools=tool_calls,
                    model=model,
                    messages=messages,
                    response=response,
                    anthropic_messages_provider_config=anthropic_messages_provider_config,
                    anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
                    logging_obj=logging_obj,
                    stream=stream,
                    kwargs=kwargs_with_provider,
                ),
                logging_obj=logging_obj,
                response=response,
                stream=stream,
            )

            response_override: object = plan.response_override
            if response_override is not None:
                return self._maybe_wrap_in_fake_stream(response_override, logging_obj, api_surface)
            if plan.terminate:
                verbose_logger.debug(
                    "Agentic loop terminated by callback=%s reason=%s",
                    callback.__class__.__name__,
                    plan.stop_reason,
                )
                return self._maybe_wrap_in_fake_stream(
                    _AGENTIC_HOOK_RESULT.validate_python(
                        await callback.async_post_agentic_loop_response_hook(
                            response=self._finalize_refused_agentic_response(response=response, tool_calls=tool_calls),
                            plan=plan,
                            kwargs={**kwargs_with_provider, "stream": stream},
                        )
                    ),
                    logging_obj,
                    api_surface,
                )
            if not plan.run_agentic_loop:
                continue

            if api_surface == "responses":
                return await bill_first_round_on_failure(
                    self._execute_responses_agentic_plan(
                        plan=plan,
                        model=model,
                        response_api_optional_request_params=anthropic_messages_optional_request_params,
                        logging_obj=logging_obj,
                        kwargs=kwargs_with_provider,
                        depth=depth,
                        max_loops=max_loops,
                        fingerprints=fingerprints,
                        fingerprint=fingerprint,
                        callback=callback,
                        first_round=response,
                    ),
                    logging_obj=logging_obj,
                    response=response,
                    stream=stream,
                )

            return self._maybe_wrap_in_fake_stream(
                await bill_first_round_on_failure(
                    self._execute_anthropic_agentic_plan(
                        plan=plan,
                        model=model,
                        messages=messages,
                        anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
                        logging_obj=logging_obj,
                        kwargs=kwargs_with_provider,
                        depth=depth,
                        max_loops=max_loops,
                        fingerprints=fingerprints,
                        fingerprint=fingerprint,
                        stream=stream,
                        callback=callback,
                    ),
                    logging_obj=logging_obj,
                    response=response,
                    stream=stream,
                ),
                logging_obj,
                api_surface,
            )

        # Check if we need to convert response to fake stream
        # This happens when:
        # 1. Stream was originally True but converted to False for WebSearch interception
        # 2. No agentic loop ran (LLM didn't use the tool)
        # 3. We have a non-streaming response that needs to be converted to streaming
        result: Final = self._maybe_wrap_in_fake_stream(response, logging_obj, api_surface)
        if result is not response:
            return result

        return None

    async def _call_agentic_chat_completion_hooks(
        self,
        response: ModelResponse,
        model: str,
        messages: list[dict[str, object]],
        optional_params: dict[str, object],
        logging_obj: "LiteLLMLoggingObj",
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict[str, object],
    ) -> Any | None:
        """
        Call agentic chat completion hooks for all custom loggers (Chat Completions API).

        1. Call async_should_run_chat_completion_agentic_loop to check if agentic loop is needed
        2. If yes, call async_run_chat_completion_agentic_loop to execute the loop

        Returns the response from agentic loop, or None if no hook runs.
        """
        agentic_response: Final = await bill_first_round_on_failure(
            run_chat_completion_agentic_hooks(
                response=response,
                model=model,
                messages=messages,
                optional_params=optional_params,
                kwargs=kwargs or {},
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                stream=stream,
            ),
            logging_obj=logging_obj,
            response=response,
            stream=stream,
        )
        if agentic_response is not None:
            return agentic_response

        # Check if we need to convert response to fake stream for chat completions
        # This happens when:
        # 1. Stream was originally True but converted to False for WebSearch interception
        # 2. No agentic loop ran (LLM didn't use the tool)
        # 3. We have a non-streaming response that needs to be converted to streaming
        websearch_converted_stream: Final = (
            logging_obj.model_call_details.get("websearch_interception_converted_stream", False)
            if logging_obj is not None
            else False
        )

        if websearch_converted_stream:
            from litellm._logging import verbose_logger
            from litellm.llms.base_llm.base_model_iterator import (
                convert_model_response_to_streaming,
            )

            verbose_logger.debug(
                "WebSearchInterception: No tool call made, converting non-streaming chat completion to fake stream"
            )

            # Convert the non-streaming ModelResponse to a fake stream
            if hasattr(response, "choices"):
                # Use the existing converter for ModelResponse
                fake_stream: Final = convert_model_response_to_streaming(response)
                return fake_stream

        return None

    def _raise_for_provider_error_status(
        self,
        response: httpx.Response,
        provider_config: Union[
            BaseConfig,
            BaseRerankConfig,
            BaseResponsesAPIConfig,
            BaseImageEditConfig,
            BaseImageGenerationConfig,
            BaseVectorStoreConfig,
            BaseVectorStoreFilesConfig,
            BaseGoogleGenAIGenerateContentConfig,
            BaseAnthropicMessagesConfig,
            BaseBatchesConfig,
            BaseVideoConfig,
            BaseSearchConfig,
            BaseTextToSpeechConfig,
            BaseSkillsAPIConfig,
            "BasePassthroughConfig",
            "BaseContainerConfig",
            BaseEvalsAPIConfig,
            BaseRealtimeHTTPConfig,
        ],
    ) -> None:
        if not httpx.codes.is_error(response.status_code):
            return
        try:
            provider_error: Final = provider_config.get_error_class(
                error_message=redact_aws_sigv4_echoes(response.text),
                status_code=response.status_code,
                headers=response.headers,
            )
        except (BaseLLMException, openai.APIError) as raised_by_config:
            raise with_provider_reply(raised_by_config, response)
        raise with_provider_reply(provider_error, response)

    def _handle_error(
        self,
        e: Exception,
        provider_config: Union[
            BaseConfig,
            BaseDecisionsConfig,
            BaseExtractionConfig,
            BaseRerankConfig,
            BaseResponsesAPIConfig,
            BaseImageEditConfig,
            BaseImageGenerationConfig,
            BaseVectorStoreConfig,
            BaseVectorStoreFilesConfig,
            BaseGoogleGenAIGenerateContentConfig,
            BaseAnthropicMessagesConfig,
            BaseBatchesConfig,
            BaseVideoConfig,
            BaseSearchConfig,
            BaseTextToSpeechConfig,
            BaseSkillsAPIConfig,
            "BasePassthroughConfig",
            "BaseContainerConfig",
            BaseEvalsAPIConfig,
            BaseRealtimeHTTPConfig,
        ],
    ):
        error: Final = _unwrap_provider_error(e)
        received_status_code: Final = (
            error.response.status_code
            if isinstance(error, httpx.HTTPStatusError)
            else getattr(error, "status_code", None)
        )
        status_code = received_status_code if isinstance(received_status_code, int) else 500
        error_headers = getattr(error, "headers", None)
        if isinstance(error, httpx.HTTPStatusError):
            error_text = error.response.text
        else:
            error_text = getattr(error, "text", str(error))
        error_response: Final[object] = getattr(error, "response", None)
        if error_headers is None and error_response:
            error_headers = getattr(error_response, "headers", None)
        if error_response and hasattr(error_response, "text"):
            error_text = getattr(error_response, "text", None) or error_text
        if error_headers:
            error_headers = dict(error_headers)
        else:
            error_headers = {}
        error_message: Final = redact_aws_sigv4_echoes(error_text)

        if provider_config is None:
            raise with_provider_reply(
                BaseLLMException(
                    status_code=status_code,
                    message=error_message,
                    headers=error_headers,
                    status_code_is_synthesized=not isinstance(received_status_code, int),
                ),
                error_response,
            )

        try:
            provider_error: Final = provider_config.get_error_class(
                error_message=error_message,
                status_code=status_code,
                headers=error_headers,
            )
        except (BaseLLMException, openai.APIError) as raised_by_config:
            raise with_provider_reply(raised_by_config, error_response)
        if not isinstance(received_status_code, int):
            provider_error.status_code_is_synthesized = True
        raise with_provider_reply(provider_error, error_response) from error

    def handle_error(
        self,
        e: Exception,
        provider_config: Union[
            BaseConfig,
            BaseRerankConfig,
            BaseResponsesAPIConfig,
            BaseImageEditConfig,
            BaseImageGenerationConfig,
            BaseVectorStoreConfig,
            BaseVectorStoreFilesConfig,
            BaseGoogleGenAIGenerateContentConfig,
            BaseAnthropicMessagesConfig,
            BaseBatchesConfig,
            BaseVideoConfig,
            BaseSearchConfig,
            BaseTextToSpeechConfig,
            BaseSkillsAPIConfig,
            "BasePassthroughConfig",
            "BaseContainerConfig",
            BaseEvalsAPIConfig,
            BaseRealtimeHTTPConfig,
        ],
    ) -> None:
        return self._handle_error(e, provider_config)

    @staticmethod
    def _append_query_params(url: str, query_params: RealtimeQueryParams | None) -> str:
        """Append query_params to url, skipping keys already present in the URL."""
        if not query_params:
            return url
        from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

        parsed: Final = urlparse(url)
        existing: Final = dict(parse_qsl(parsed.query))
        extras: Final = {k: v for k, v in query_params.items() if k not in existing}
        if not extras:
            return url
        new_query: Final = parsed.query + ("&" if parsed.query else "") + urlencode(extras)
        return urlunparse(parsed._replace(query=new_query))

    @staticmethod
    async def _open_realtime_backend_ws(
        websockets_module: _WebsocketsModule,
        url: str,
        headers: dict,
        ssl_context: bool | str | ssl.SSLContext | None,
        *,
        open_timeout: float = 8.0,
        max_attempts: int = 3,
    ) -> "ClientConnection":
        """Open the backend realtime websocket, retrying a hung open handshake.

        The upstream Live handshake (e.g. Gemini Live) intermittently hangs on
        open; waiting longer never recovers a hung attempt, but a fresh attempt
        almost always connects in ~1s. So bound each attempt with ``open_timeout``
        and retry, instead of surfacing one slow handshake to the caller as a
        fatal 1011. A bounded attempt that timed out already spaced out the
        retry, so no extra backoff is needed. Deterministic rejections (auth /
        handshake status) are not retried.
        """
        # Handshake-status rejections are deterministic (auth / 4xx): retrying
        # cannot help and the caller must see the upstream status, not a generic
        # 1011. websockets <15 raises InvalidStatusCode, >=15 raises InvalidStatus.
        deterministic_errors: Final = tuple(
            exc
            for exc in (
                getattr(websockets_module.exceptions, "InvalidStatus", None),
                getattr(websockets_module.exceptions, "InvalidStatusCode", None),
            )
            if exc is not None
        )
        last_exc: BaseException | None = None
        for _ in range(max_attempts):
            try:
                return await websockets_module.connect(
                    url,
                    additional_headers=headers,
                    max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
                    ssl=ssl_context,
                    open_timeout=open_timeout,
                )
            except deterministic_errors:
                raise
            except (
                TimeoutError,
                OSError,
                websockets_module.exceptions.WebSocketException,
            ) as e:
                last_exc = e
        assert last_exc is not None  # loop only exits via return or a captured exc
        raise last_exc

    async def async_realtime(
        self,
        model: str,
        websocket: _RealtimeClientWebSocket,
        logging_obj: LiteLLMLoggingObj,
        provider_config: BaseRealtimeConfig,
        headers: dict,
        api_base: str | None = None,
        api_key: str | None = None,
        client: object | None = None,
        timeout: float | None = None,
        user_api_key_dict: object | None = None,
        litellm_metadata: dict[str, object] | None = None,
        query_params: RealtimeQueryParams | None = None,
    ):
        import websockets

        url: Final = provider_config.get_complete_url(api_base, model, api_key)
        headers = provider_config.validate_environment(
            headers=headers,
            model=model,
            api_key=api_key,
        )

        try:
            ssl_context: Final = realtime_ssl_for_url(url)
            provider_backend: Final = await provider_config.open_backend(url, headers)
            backend_ws: Final = provider_config.wrap_backend(
                provider_backend
                if provider_backend is not None
                else await self._open_realtime_backend_ws(websockets, url, headers, ssl_context)
            )
            async with backend_ws:
                _request_data: Final[dict[str, object]] = {}
                if litellm_metadata:
                    _request_data["litellm_metadata"] = litellm_metadata
                realtime_streaming: Final = RealTimeStreaming(
                    websocket,
                    backend_ws,
                    logging_obj,
                    provider_config,
                    model,
                    user_api_key_dict=user_api_key_dict,
                    request_data=_request_data,
                    force_transcription_model=(
                        model if (query_params or {}).get("intent") == "transcription" else None
                    ),
                )

                # Auto-send session setup at connect unless the provider builds it from the
                # client's first session.update (Gemini/Vertex AI Live accept exactly one
                # setup, so RealTimeStreaming sends theirs on the first client message).
                # Build the streaming handler first so a transcription guardrail's
                # auto-response disable can be folded into this one setup: Gemini
                # rejects a second setup, so a follow-up disable would be dropped
                # and the guardrail bypassed.
                _session_config: str | None = None
                sends_setup_at_connect: Final = (
                    provider_config.requires_session_configuration()
                    and not provider_config.builds_setup_from_session_update()
                )
                if sends_setup_at_connect:
                    _session_config = provider_config.session_configuration_request(model)
                    if _session_config:
                        _session_config = realtime_streaming.maybe_inject_guardrail_auto_response_disable(
                            _session_config
                        )
                        await backend_ws.send(_session_config)
                        realtime_streaming.session_configuration_request = _session_config

                if not _session_config:
                    synthetic_session: Final = provider_config.transform_session_created_event(
                        model=model,
                        logging_session_id=logging_obj.litellm_trace_id,
                        session_configuration_request=None,
                    )
                    if synthetic_session is not None:
                        await realtime_streaming.send_synthetic_session_created(synthetic_session)

                await realtime_streaming.bidirectional_forward()

        except websockets.exceptions.InvalidStatus as e:
            verbose_logger.exception("Error connecting to backend: %s", e)
            await close_after_upstream_handshake_refusal(websocket, e.response.status_code)
        except Exception as e:
            verbose_logger.exception("Error connecting to backend: %s", e)
            redacted_error: Final = redact_string(str(e))
            try:
                await websocket.send_text(realtime_error_event(redacted_error, error_type="server_error"))
            except Exception:  # noqa: BLE001  # best-effort notice: a dead client socket must not skip the close below
                verbose_logger.debug("Could not send realtime error event to client; closing anyway")
            try:
                await websocket.close(
                    code=1011,
                    reason=websocket_close_reason(
                        redact_string(f"Internal server error: {e}"),
                        fallback="Internal server error",
                    ),
                )
            except RuntimeError as close_error:
                if "already completed" in str(close_error) or "websocket.close" in str(close_error):
                    # The WebSocket is already closed or the response is completed, so we can ignore this error
                    pass
                else:
                    # If it's a different RuntimeError, we might want to log it or handle it differently
                    raise Exception(f"Unexpected error while closing WebSocket: {close_error}")

    async def async_realtime_client_secret_handler(
        self,
        api_base: str,
        api_key: str,
        request_data: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        provider_config: BaseRealtimeHTTPConfig | None = None,
        model: str | None = None,
        extra_headers: Mapping[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        api_version: str | None = None,
    ) -> httpx.Response:
        """
        Forward POST /v1/realtime/client_secrets to upstream provider.

        Uses provider_config (BaseRealtimeHTTPConfig) for URL construction and
        header auth when available; falls back to the legacy OpenAI-style defaults.
        """
        return await self._async_realtime_session_post(
            endpoint="client_secrets",
            api_base=api_base,
            api_key=api_key,
            request_data=request_data,
            logging_obj=logging_obj,
            timeout=timeout,
            provider_config=provider_config,
            model=model,
            extra_headers=extra_headers,
            client=client,
            api_version=api_version,
        )

    async def async_realtime_transcription_session_handler(
        self,
        api_base: str,
        api_key: str,
        request_data: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        provider_config: BaseRealtimeHTTPConfig | None = None,
        model: str | None = None,
        extra_headers: Mapping[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        api_version: str | None = None,
    ) -> httpx.Response:
        """Forward POST /v1/realtime/transcription_sessions to upstream provider."""
        return await self._async_realtime_session_post(
            endpoint="transcription_sessions",
            api_base=api_base,
            api_key=api_key,
            request_data=request_data,
            logging_obj=logging_obj,
            timeout=timeout,
            provider_config=provider_config,
            model=model,
            extra_headers=extra_headers,
            client=client,
            api_version=api_version,
        )

    async def async_realtime_translation_client_secret_handler(
        self,
        api_base: str,
        api_key: str,
        request_data: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        provider_config: BaseRealtimeHTTPConfig | None = None,
        model: str | None = None,
        extra_headers: Mapping[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        api_version: str | None = None,
    ) -> httpx.Response:
        return await self._async_realtime_session_post(
            endpoint="translation_client_secrets",
            api_base=api_base,
            api_key=api_key,
            request_data=request_data,
            logging_obj=logging_obj,
            timeout=timeout,
            provider_config=provider_config,
            model=model,
            extra_headers=extra_headers,
            client=client,
            api_version=api_version,
        )

    async def _async_realtime_session_post(
        self,
        endpoint: Literal["client_secrets", "transcription_sessions", "translation_client_secrets"],
        api_base: str,
        api_key: str,
        request_data: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        provider_config: BaseRealtimeHTTPConfig | None = None,
        model: str | None = None,
        extra_headers: Mapping[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        api_version: str | None = None,
    ) -> httpx.Response:
        """
        Shared POST flow for the realtime HTTP session endpoints
        (client_secrets and transcription_sessions).

        Uses provider_config (BaseRealtimeHTTPConfig) for URL construction and
        header auth when available; falls back to the legacy OpenAI-style defaults.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.OPENAI,
            )
        else:
            async_httpx_client = client

        if provider_config is not None:
            if endpoint == "transcription_sessions":
                url = provider_config.get_transcription_session_url(
                    api_base=api_base, model=model or "", api_version=api_version
                )
            elif endpoint == "translation_client_secrets":
                url = provider_config.get_translation_client_secret_url(
                    api_base=api_base, model=model or "", api_version=api_version
                )
            else:
                url = provider_config.get_complete_url(api_base=api_base, model=model or "", api_version=api_version)
            headers: dict[str, object] = provider_config.validate_environment(
                headers={}, model=model or "", api_key=api_key
            )
        else:
            endpoint_path: Final = (
                "translations/client_secrets" if endpoint == "translation_client_secrets" else endpoint
            )
            url = join_api_base(api_base, f"v1/realtime/{endpoint_path}")
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

        if extra_headers:
            headers.update(extra_headers)

        logging_obj.pre_call(
            input=request_data,
            api_key="",
            additional_args={
                "complete_input_dict": request_data,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            return await async_httpx_client.post(
                url=url,
                headers=headers,
                json=request_data,
                timeout=timeout,
            )
        except Exception as e:
            if provider_config is not None:
                raise self._handle_error(
                    e=e,
                    provider_config=provider_config,
                )
            raise

    @staticmethod
    def _get_realtime_async_http_client(client: object | None) -> AsyncHTTPHandler:
        if isinstance(client, AsyncHTTPHandler):
            return client
        return get_async_httpx_client(llm_provider=litellm.LlmProviders.OPENAI)

    async def async_realtime_calls_handler(
        self,
        api_base: str,
        openai_ephemeral_key: str,
        sdp_body: bytes,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        provider_config: BaseRealtimeHTTPConfig | None = None,
        model: str | None = None,
        session_config: Mapping[str, object] | None = None,
        extra_headers: Mapping[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        api_version: str | None = None,
        translation: bool = False,
    ) -> httpx.Response:
        """
        Forward POST /v1/realtime/calls (SDP exchange) to upstream provider.

        Uses provider_config (BaseRealtimeHTTPConfig) for URL construction and
        header auth when available; falls back to the legacy OpenAI-style defaults.

        OpenAI's GA realtime API expects multipart/form-data with:
          - sdp: the SDP offer (text)
          - session: JSON string with {"type": "realtime", "model": "...", ...}
        """
        session_data: Final[dict[str, object]] = {  # mutable-ok: model and session type are resolved locally
            **(session_config or {})
        }
        if "type" not in session_data:
            session_data["type"] = "translation" if translation else "realtime"
        if "model" not in session_data and model:
            session_data["model"] = model

        sdp_text: Final = sdp_body.decode("utf-8") if isinstance(sdp_body, bytes) else sdp_body

        async_httpx_client: Final = self._get_realtime_async_http_client(client)

        if provider_config is not None:
            url = (
                provider_config.get_translation_calls_url(api_base=api_base, model=model or "", api_version=api_version)
                if translation
                else provider_config.get_realtime_calls_url(
                    api_base=api_base, model=model or "", api_version=api_version
                )
            )
            headers: dict[str, object] = provider_config.get_realtime_calls_headers(ephemeral_key=openai_ephemeral_key)
        else:
            path: Final = "translations/calls" if translation else "calls"
            url = join_api_base(api_base, f"v1/realtime/{path}")
            headers = {
                "Authorization": f"Bearer {openai_ephemeral_key}",
            }

        if extra_headers:
            headers.update(extra_headers)

        if translation:
            headers["Content-Type"] = "application/sdp"

        files: Final = {
            "sdp": (None, sdp_text, "text/plain"),
            "session": (None, json.dumps(session_data), "application/json"),
        }

        logging_obj.pre_call(
            input="realtime_sdp_offer",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "session": session_data,
            },
        )

        try:
            if translation:
                return await async_httpx_client.post(
                    url=url,
                    headers=headers,
                    content=sdp_text,
                    timeout=timeout,
                )
            return await async_httpx_client.post(url=url, headers=headers, files=files, timeout=timeout)
        except Exception as e:
            if provider_config is not None:
                raise self._handle_error(
                    e=e,
                    provider_config=provider_config,
                )
            raise

    async def async_responses_websocket(
        self,
        model: str,
        websocket: _ResponsesClientWebSocket,
        logging_obj: LiteLLMLoggingObj,
        responses_api_provider_config: BaseResponsesAPIConfig | None,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        litellm_metadata: dict[str, object] | None = None,
        custom_llm_provider: str | None = None,
        first_message: str | None = None,
        request_defaults: ResponsesWebSocketRequestDefaults | None = None,
        turn_admission: "ResponsesWsTurnAdmission | None" = None,
        turn_usage_recorder: "ResponsesWsTurnUsageRecorder | None" = None,
        frame_guard: "ResponsesWsFrameGuard | None" = None,
        on_unfinished_turn: Callable[[], None] | None = None,
        socket_model_check: "ResponsesWsModelCheck | None" = None,
        **kwargs: object,
    ) -> Exception | None:
        """
        Handles Responses API WebSocket mode.

        For providers with native websocket support (OpenAI, Azure):
        - Opens a persistent WebSocket to the provider's /v1/responses endpoint
        - Proxies response.create events bidirectionally for lower-latency agentic workflows

        For providers without native websocket support (all others):
        - Uses ManagedResponsesWebSocketHandler which makes HTTP streaming calls
        - Forwards events over the websocket connection
        """
        _ws_quota_callbacks: Final = _collect_ws_project_quota_callbacks()
        _ws_token_limits: Final = responses_ws_token_limits(
            _collect_ws_token_limit_callbacks(), user_api_key_dict, _ws_model_group(litellm_metadata, model)
        )

        _ws_guardrail_callbacks: list = []
        _ws_output_guardrail_callbacks: list = []
        try:
            import litellm as _litellm

            # Use duck-typing so any guardrail that exposes the PII
            # masking interface works, not just _OPTIONAL_PresidioPIIMasking.
            # This avoids a layering violation (SDK importing from proxy).
            _ws_guardrail_callbacks = [
                cb
                for cb in _litellm.callbacks
                if callable(getattr(cb, "check_pii", None))
                and callable(getattr(cb, "get_presidio_settings_from_request_data", None))
                and callable(getattr(cb, "_unmask_pii_text", None))
                and getattr(cb, "output_parse_pii", False)
            ]
            _ws_output_guardrail_callbacks = [
                cb
                for cb in _litellm.callbacks
                if callable(getattr(cb, "check_pii", None))
                and callable(getattr(cb, "get_presidio_settings_from_request_data", None))
                and getattr(cb, "apply_to_output", False)
            ]
        except Exception as _guardrail_exc:
            verbose_logger.warning(
                "Responses WebSocket: failed to collect guardrail callbacks — PII masking will be skipped. Error: %s",
                _guardrail_exc,
            )

        if responses_api_provider_config is None or not responses_api_provider_config.supports_native_websocket():
            from litellm.responses.streaming_iterator import (
                ManagedResponsesWebSocketHandler,
            )

            handler: Final = ManagedResponsesWebSocketHandler(
                websocket=websocket,
                model=model,
                logging_obj=logging_obj,
                user_api_key_dict=user_api_key_dict,
                litellm_metadata=litellm_metadata,
                api_key=api_key,
                api_base=api_base,
                timeout=timeout,
                custom_llm_provider=custom_llm_provider,
                first_message=first_message,
                quota_callbacks=_ws_quota_callbacks,
                turn_admission=turn_admission,
                token_limits=_ws_token_limits,
                guardrail_callbacks=_ws_guardrail_callbacks,  # pyright: ignore[reportUnknownArgumentType]  # duck-typed callbacks from litellm.callbacks
                frame_guard=frame_guard,
                on_unfinished_turn=on_unfinished_turn,
                socket_model_check=socket_model_check,
                **kwargs,
            )
            return await handler.run()

        import websockets
        from websockets.asyncio.client import ClientConnection

        litellm_params: Final = GenericLiteLLMParams.model_validate(
            {
                "api_base": api_base,
                "api_key": api_key,
                **kwargs,
            }
        )
        headers: Final = await asyncio.to_thread(
            responses_api_provider_config.validate_environment,
            headers={},
            model=model,
            litellm_params=litellm_params,
        )
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        provider_ws_url: Final[str] = responses_api_provider_config.get_websocket_url(
            api_base=api_base,
            litellm_params=dict(litellm_params),
        )
        # Some providers (e.g. OpenAI) require ?model= in the WebSocket URL.
        # Providers that send the model in the request body (e.g. Azure) set
        # model_in_websocket_url() to False to suppress this append.
        _parsed: Final = urlparse(provider_ws_url)
        _qs: Final = parse_qs(_parsed.query)
        ws_url: Final = (
            urlunparse(_parsed._replace(query=urlencode({k: v[0] for k, v in {**_qs, "model": [model]}.items()})))
            if responses_api_provider_config.model_in_websocket_url() and "model" not in _qs
            else provider_ws_url
        )

        try:
            ssl_context: Final = realtime_ssl_for_url(ws_url)

            logging_obj.pre_call(
                input=None,
                api_key=api_key or "",
                additional_args={
                    "api_base": ws_url,
                    "headers": headers,
                    "complete_input_dict": {"mode": "responses_websocket"},
                },
            )

            @asynccontextmanager
            async def _backend_connection():
                if _rust_responses_websocket_enabled(custom_llm_provider):
                    from litellm.rust_bridge.responses import websocket as rust_responses_websocket

                    rust_backend: Final = await rust_responses_websocket.connect(
                        url=ws_url,
                        headers={str(key): str(value) for key, value in headers.items()},
                        timeout=timeout,
                    )
                    if rust_backend is not None:
                        yield rust_backend
                        return

                async with websockets.connect(
                    ws_url,
                    additional_headers=headers,
                    max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
                    ssl=ssl_context,
                ) as backend:
                    yield backend

            async with _backend_connection() as backend_ws:
                _request_data: Final[dict[str, object]] = {}
                if litellm_metadata:
                    _request_data["litellm_metadata"] = litellm_metadata

                streaming: Final = ResponsesWebSocketStreaming(
                    websocket=websocket,
                    backend_ws=cast(ClientConnection, backend_ws),
                    logging_obj=logging_obj,
                    user_api_key_dict=user_api_key_dict,
                    request_data=_request_data,
                    first_message=first_message,
                    guardrail_callbacks=_ws_guardrail_callbacks,
                    output_guardrail_callbacks=_ws_output_guardrail_callbacks,
                    quota_callbacks=_ws_quota_callbacks,
                    authorized_model=model,
                    custom_llm_provider=custom_llm_provider,
                    request_defaults=request_defaults,
                    turn_admission=turn_admission,
                    token_limits=_ws_token_limits,
                    turn_usage_recorder=turn_usage_recorder,
                    frame_guard=frame_guard,
                    on_unfinished_turn=on_unfinished_turn,
                )
                return await streaming.bidirectional_forward()

        except websockets.exceptions.InvalidStatus as e:
            verbose_logger.exception("Error connecting to responses WS backend: %s", e)
            await close_after_upstream_handshake_refusal(websocket, e.response.status_code)
        except Exception as e:
            verbose_logger.exception("Error in responses WS: %s", e)
            try:
                await websocket.close(code=1011, reason=redact_string(f"Internal server error: {e}"))
            except RuntimeError as close_error:
                if "already completed" in str(close_error) or "websocket.close" in str(close_error):
                    pass
                else:
                    raise Exception(f"Unexpected error while closing WebSocket: {close_error}")
        return None

    def image_edit_handler(
        self,
        model: str,
        image: FileTypes | Sequence[FileTypes | None] | None,
        prompt: str | None,
        image_edit_provider_config: BaseImageEditConfig,
        image_edit_optional_request_params: Mapping[str, Any],
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
    ) -> ImageResponse | ImageStream | Coroutine[object, object, ImageResponse | AsyncImageStream]:
        """

        Handles image edit requests.
        When _is_async=True, returns a coroutine instead of making the call directly.
        """
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_image_edit_handler(
                model=model,
                image=image,
                prompt=prompt,
                image_edit_provider_config=image_edit_provider_config,
                image_edit_optional_request_params=image_edit_optional_request_params,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                fake_stream=fake_stream,
                litellm_metadata=litellm_metadata,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = image_edit_provider_config.validate_environment(
            api_key=litellm_params.api_key,
            headers=image_edit_optional_request_params.get("extra_headers", {}) or {},
            model=model,
            litellm_params=dict(litellm_params),
            api_base=litellm_params.api_base,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = image_edit_provider_config.get_complete_url(
            model=model,
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        data, files = image_edit_provider_config.transform_image_edit_request(
            model=model,
            image=image,
            prompt=prompt,
            image_edit_optional_request_params=image_edit_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        data = image_edit_provider_config.finalize_image_edit_request_data(data, api_base)

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": files,
                "api_base": api_base,
                "headers": headers,
            },
        )

        request_count: Final = image_edit_provider_config.get_request_count(
            model,
            image_edit_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # legacy handler params are untyped dicts
        )
        json_body: Final = image_edit_provider_config.uses_json_body(image, image_edit_optional_request_params)
        stream_body: Final = _ascii_image_edit_stream_body(data, files)

        def send(stream: bool = False) -> httpx.Response:
            if stream_body is not None:
                return sync_httpx_client.post(  # pyright: ignore[reportUnknownMemberType]  # legacy post signature has untyped parameters
                    url=api_base,
                    headers=_image_edit_stream_headers(headers, stream_body),  # pyright: ignore[reportUnknownArgumentType]  # legacy provider headers are untyped
                    content=_ImageEditContent(stream_body),
                    timeout=timeout,
                    stream=stream,
                )
            if json_body:
                return sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    json=data,
                    timeout=timeout,
                    stream=stream,
                )
            return sync_httpx_client.post(
                url=api_base,
                headers=headers,
                data=data,
                files=files,
                timeout=timeout,
                stream=stream,
            )

        def send_streamed() -> ImageStream | httpx.Response:
            try:
                response: Final = send(stream=True)
            except Exception as e:  # noqa: BLE001  # provider boundary: mapped like every other image edit failure
                raise self._handle_error(e=e, provider_config=image_edit_provider_config)
            if not is_event_stream(response.headers):
                _ = response.read()
                return response
            return ImageStream(
                events=image_events_from_sse(response.iter_text()),
                close=response.close,
                headers=response.headers,
                logging_obj=logging_obj,
                map_exception=litellm_exception_mapper(logging_obj.model_call_details),
            )

        streamed: Final = (
            send_streamed() if image_stream_requested(image_edit_optional_request_params.get("stream")) else None
        )
        if isinstance(streamed, ImageStream):
            return streamed
        responses, failure = split_outcomes(run_concurrently(request_count, send) if streamed is None else (streamed,))
        served, unserved = partition_outcomes(
            outcomes_of(
                lambda response: image_edit_provider_config.transform_image_edit_response(
                    model=model,
                    raw_response=response,
                    logging_obj=logging_obj,
                ),
                responses,
            )
        )
        if failure is not None:
            record_partial_image_spend(logging_obj, billed_answers(served, unserved))
            raise self._handle_error(e=failure, provider_config=image_edit_provider_config)
        image_edit_response: Final = settle_image_answers(logging_obj, served, unserved)
        set_provider_response_headers_in_hidden_params(image_edit_response, responses[0].headers)
        return image_edit_response

    async def async_image_edit_handler(
        self,
        model: str,
        image: FileTypes | Sequence[FileTypes | None] | None,
        prompt: str | None,
        image_edit_provider_config: BaseImageEditConfig,
        image_edit_optional_request_params: Mapping[str, Any],
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
    ) -> ImageResponse | AsyncImageStream:
        """
        Async version of the image edit handler.
        Uses async HTTP client to make requests.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            image_edit_provider_config.validate_environment,
            api_key=litellm_params.api_key,
            headers=image_edit_optional_request_params.get("extra_headers", {}) or {},
            model=model,
            litellm_params=dict(litellm_params),
            api_base=litellm_params.api_base,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = image_edit_provider_config.get_complete_url(
            model=model,
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        data, files = await image_edit_provider_config.async_transform_image_edit_request(
            model=model,
            image=image,
            prompt=prompt,
            image_edit_optional_request_params=image_edit_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        data = image_edit_provider_config.finalize_image_edit_request_data(data, api_base)

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        request_count: Final = image_edit_provider_config.get_request_count(
            model,
            image_edit_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # legacy handler params are untyped dicts
        )
        json_body: Final = image_edit_provider_config.uses_json_body(image, image_edit_optional_request_params)
        stream_body: Final = _ascii_image_edit_stream_body(data, files)

        async def send(stream: bool = False) -> httpx.Response:
            if stream_body is not None:
                return await async_httpx_client.post(  # pyright: ignore[reportUnknownMemberType]  # legacy post signature has untyped parameters
                    url=api_base,
                    headers=_image_edit_stream_headers(headers, stream_body),  # pyright: ignore[reportUnknownArgumentType]  # legacy provider headers are untyped
                    content=_AsyncImageEditContent(stream_body),
                    timeout=timeout,
                    stream=stream,
                )
            if json_body:
                return await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    json=data,
                    timeout=timeout,
                    stream=stream,
                )
            return await async_httpx_client.post(
                url=api_base,
                headers=headers,
                data=data,
                files=files,
                timeout=timeout,
                stream=stream,
            )

        async def send_streamed() -> AsyncImageStream | httpx.Response:
            try:
                response: Final = await send(stream=True)
            except Exception as e:  # noqa: BLE001  # provider boundary: mapped like every other image edit failure
                raise self._handle_error(e=e, provider_config=image_edit_provider_config)
            if not is_event_stream(response.headers):
                _ = await response.aread()
                return response
            return AsyncImageStream(
                events=aimage_events_from_sse(response.aiter_text()),
                close=response.aclose,
                headers=response.headers,
                logging_obj=logging_obj,
                map_exception=litellm_exception_mapper(logging_obj.model_call_details),
            )

        streamed: Final = (
            await send_streamed() if image_stream_requested(image_edit_optional_request_params.get("stream")) else None
        )
        if isinstance(streamed, AsyncImageStream):
            return streamed
        responses, failure = split_outcomes(
            await asyncio.gather(*(send() for _ in range(request_count)), return_exceptions=True)
            if streamed is None
            else (streamed,)
        )
        served, unserved = partition_outcomes(
            outcomes_of(
                lambda response: image_edit_provider_config.transform_image_edit_response(
                    model=model,
                    raw_response=response,
                    logging_obj=logging_obj,
                ),
                responses,
            )
        )
        if failure is not None:
            record_partial_image_spend(logging_obj, billed_answers(served, unserved))
            raise self._handle_error(e=failure, provider_config=image_edit_provider_config)
        image_edit_response: Final = settle_image_answers(logging_obj, served, unserved)
        set_provider_response_headers_in_hidden_params(image_edit_response, responses[0].headers)
        return image_edit_response

    def image_generation_handler(
        self,
        model: str,
        prompt: str,
        image_generation_provider_config: BaseImageGenerationConfig,
        image_generation_optional_request_params: dict,
        custom_llm_provider: str,
        litellm_params: dict,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        api_key: str | None = None,
        max_retries: int = 0,
    ) -> ImageResponse | Coroutine[object, object, ImageResponse]:
        """
        Handles image generation requests.
        When _is_async=True, returns a coroutine instead of making the call directly.
        """
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_image_generation_handler(
                model=model,
                prompt=prompt,
                image_generation_provider_config=image_generation_provider_config,
                image_generation_optional_request_params=image_generation_optional_request_params,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                fake_stream=fake_stream,
                litellm_metadata=litellm_metadata,
                api_key=api_key,
                max_retries=max_retries,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = image_generation_provider_config.validate_environment(
            api_key=api_key,
            headers=image_generation_optional_request_params.get("extra_headers", {}) or {},
            model=model,
            messages=[],
            optional_params=image_generation_optional_request_params,
            litellm_params=dict(litellm_params),
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = image_generation_provider_config.get_complete_url(
            model=model,
            api_base=litellm_params.get("api_base", None),
            api_key=litellm_params.get("api_key", None),
            optional_params=image_generation_optional_request_params,
            litellm_params=dict(litellm_params),
        )

        data: Final = image_generation_provider_config.transform_image_generation_request(
            model=model,
            prompt=prompt,
            optional_params=image_generation_optional_request_params,
            litellm_params=dict(litellm_params),
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        def send() -> httpx.Response:
            if image_generation_provider_config.use_multipart_form_data():
                return sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=data,
                    files={"none": ""},  # Forces multipart/form-data
                    timeout=timeout,
                )
            return sync_httpx_client.post(
                url=api_base,
                headers=headers,
                json=data,
                timeout=timeout,
            )

        responses, failure = split_outcomes(
            run_concurrently(
                image_generation_provider_config.get_request_count(
                    model,
                    image_generation_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # legacy handler params are untyped dicts
                ),
                retried(send, max_retries),
            )
        )
        served, unserved = partition_outcomes(
            outcomes_of(
                lambda response: image_generation_provider_config.transform_image_generation_response(
                    model=model,
                    raw_response=response,
                    model_response=litellm.ImageResponse(),
                    logging_obj=logging_obj,
                    request_data=data,
                    optional_params=image_generation_optional_request_params,
                    litellm_params=dict(litellm_params),
                    encoding=None,
                ),
                responses,
            )
        )
        if failure is not None:
            record_partial_image_spend(logging_obj, billed_answers(served, unserved))
            raise self._handle_error(e=failure, provider_config=image_generation_provider_config)
        model_response: Final[ImageResponse] = settle_image_answers(logging_obj, served, unserved)
        set_provider_response_headers_in_hidden_params(model_response, responses[0].headers)

        return model_response

    async def async_image_generation_handler(
        self,
        model: str,
        prompt: str,
        image_generation_provider_config: BaseImageGenerationConfig,
        image_generation_optional_request_params: dict,
        custom_llm_provider: str,
        litellm_params: dict,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        api_key: str | None = None,
        max_retries: int = 0,
    ) -> ImageResponse:
        """
        Async version of the image generation handler.
        Uses async HTTP client to make requests.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),  # pyright: ignore[reportUnknownArgumentType]  # aimage_generation takes untyped dict
            )

        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = image_generation_provider_config.validate_environment(
            api_key=api_key,
            headers=image_generation_optional_request_params.get("extra_headers", {}) or {},
            model=model,
            messages=[],
            optional_params=image_generation_optional_request_params,
            litellm_params=dict(litellm_params),
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = image_generation_provider_config.get_complete_url(
            model=model,
            api_base=litellm_params.get("api_base", None),
            api_key=litellm_params.get("api_key", None),
            optional_params=image_generation_optional_request_params,
            litellm_params=dict(litellm_params),
        )

        data: Final = image_generation_provider_config.transform_image_generation_request(
            model=model,
            prompt=prompt,
            optional_params=image_generation_optional_request_params,
            litellm_params=dict(litellm_params),
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        async def send() -> httpx.Response:
            if image_generation_provider_config.use_multipart_form_data():
                return await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=data,
                    files={"none": ""},  # Forces multipart/form-data
                    timeout=timeout,
                )
            return await async_httpx_client.post(
                url=api_base,
                headers=headers,
                json=data,
                timeout=timeout,
            )

        request_count: Final = image_generation_provider_config.get_request_count(
            model,
            image_generation_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # legacy handler params are untyped dicts
        )
        retrying_send: Final = async_retried(send, max_retries)
        responses, failure = split_outcomes(
            await asyncio.gather(*(retrying_send() for _ in range(request_count)), return_exceptions=True)
        )
        served, unserved = partition_outcomes(
            await asyncio.gather(
                *(
                    image_generation_provider_config.async_transform_image_generation_response(
                        model=model,
                        raw_response=response,
                        model_response=litellm.ImageResponse(),
                        logging_obj=logging_obj,
                        request_data=data,
                        optional_params=image_generation_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # legacy handler params are untyped dicts
                        litellm_params=dict(litellm_params),  # pyright: ignore[reportUnknownArgumentType]  # legacy handler params are untyped dicts
                        encoding=None,
                    )
                    for response in responses
                ),
                return_exceptions=True,
            )
        )
        if failure is not None:
            record_partial_image_spend(logging_obj, billed_answers(served, unserved))
            raise self._handle_error(e=failure, provider_config=image_generation_provider_config)
        model_response: Final[ImageResponse] = settle_image_answers(logging_obj, served, unserved)
        set_provider_response_headers_in_hidden_params(model_response, responses[0].headers)

        return model_response

    ###### VIDEO GENERATION HANDLER ######
    def video_generation_handler(
        self,
        model: str,
        prompt: str,
        video_generation_provider_config: BaseVideoConfig,
        video_generation_optional_request_params: dict,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        api_key: str | None = None,
    ) -> VideoObject | Coroutine[object, object, VideoObject]:
        """
        Handles video generation requests.
        When _is_async=True, returns a coroutine instead of making the call directly.
        """
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_video_generation_handler(
                model=model,
                prompt=prompt,
                video_generation_provider_config=video_generation_provider_config,
                video_generation_optional_request_params=video_generation_optional_request_params,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                fake_stream=fake_stream,
                litellm_metadata=litellm_metadata,
                api_key=api_key,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = video_generation_provider_config.validate_environment(
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=video_generation_optional_request_params.get("extra_headers", {}) or {},
            model=model,
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base = video_generation_provider_config.get_complete_url(
            model=model,
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        data: dict[str, object]  # mutable-ok: the callee's own dict
        (
            data,
            files,
            api_base,
        ) = video_generation_provider_config.transform_video_create_request(
            model=model,
            prompt=prompt,
            video_create_optional_request_params=video_generation_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
            api_base=api_base,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            if files and len(files) > 0:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=timeout,
                )
            elif video_generation_provider_config.use_multipart_form_data():
                response = sync_httpx_client.post(  # rebind-ok: one of three mutually-exclusive branches
                    url=api_base,
                    headers=headers,
                    files=serialize_multipart_form_fields(data),
                    timeout=timeout,
                )
            else:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    json=data,
                    timeout=timeout,
                )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_generation_provider_config,
            )

        return read_create_answer(
            lambda: video_generation_provider_config.transform_video_create_response(
                model=model,
                raw_response=response,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                request_data=data,
            )
        )

    async def async_video_generation_handler(
        self,
        model: str,
        prompt: str,
        video_generation_provider_config: "BaseVideoConfig",
        video_generation_optional_request_params: dict,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        fake_stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        api_key: str | None = None,
    ) -> VideoObject:
        """
        Async version of the video generation handler.
        Uses async HTTP client to make requests.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            video_generation_provider_config.validate_environment,
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=video_generation_optional_request_params.get("extra_headers", {}) or {},
            model=model,
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base = video_generation_provider_config.get_complete_url(
            model=model,
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        data: dict[str, object]  # mutable-ok: the callee's own dict
        (
            data,
            files,
            api_base,
        ) = video_generation_provider_config.transform_video_create_request(
            model=model,
            prompt=prompt,
            api_base=api_base,
            video_create_optional_request_params=video_generation_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            if files and len(files) > 0:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=timeout,
                )
            elif video_generation_provider_config.use_multipart_form_data():
                response = await async_httpx_client.post(  # rebind-ok: one of three mutually-exclusive branches
                    url=api_base,
                    headers=headers,
                    files=serialize_multipart_form_fields(data),
                    timeout=timeout,
                )
            else:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    json=data,
                    timeout=timeout,
                )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_generation_provider_config,
            )

        return read_create_answer(
            lambda: video_generation_provider_config.transform_video_create_response(
                model=model,
                raw_response=response,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                request_data=data,
            )
        )

    ###### VIDEO CONTENT HANDLER ######
    def video_content_handler(
        self,
        video_id: str,
        video_content_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        api_key: str | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        variant: str | None = None,
    ) -> bytes | Coroutine[object, object, bytes]:
        """
        Handle video content download requests.
        """
        if _is_async:
            return self.async_video_content_handler(
                video_id=video_id,
                video_content_provider_config=video_content_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                timeout=timeout,
                extra_headers=extra_headers,
                api_key=api_key,
                client=client,
                variant=variant,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = video_content_provider_config.validate_environment(
            headers=extra_headers or {},
            model="",
            api_key=api_key,
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_content_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: dict[str, object]  # mutable-ok: the callee's own dict
        url, data = video_content_provider_config.transform_video_content_request(
            video_id=video_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            variant=variant,
        )

        try:
            # Use POST if params contains data (e.g., Vertex AI fetchPredictOperation)
            # Otherwise use GET (e.g., OpenAI video content download)
            if data:
                response = sync_httpx_client.post(
                    url=url,
                    headers=headers,
                    json=data,
                )
            else:
                # Otherwise it's a GET request with query params
                response = sync_httpx_client.get(
                    url=url,
                    headers=headers,
                    params=data,
                )

            # Transform the response using the provider config
            self._raise_for_provider_error_status(response=response, provider_config=video_content_provider_config)
            return video_content_provider_config.transform_video_content_response(
                raw_response=response,
                logging_obj=logging_obj,
                client=sync_httpx_client,
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_content_provider_config,
            )

    async def async_video_content_handler(
        self,
        video_id: str,
        video_content_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        api_key: str | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        variant: str | None = None,
    ) -> bytes:
        """
        Async version of the video content download handler.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            video_content_provider_config.validate_environment,
            headers=extra_headers or {},
            model="",
            api_key=api_key,
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_content_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: dict[str, object]  # mutable-ok: the callee's own dict
        url, data = video_content_provider_config.transform_video_content_request(
            video_id=video_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            variant=variant,
        )

        try:
            # Use POST if params contains data (e.g., Vertex AI fetchPredictOperation)
            # Otherwise use GET (e.g., OpenAI video content download)
            if data:
                response = await async_httpx_client.post(
                    url=url,
                    headers=headers,
                    json=data,
                )
            else:
                # Otherwise it's a GET request with query params
                response = await async_httpx_client.get(
                    url=url,
                    headers=headers,
                    params=data,
                )

            # Transform the response using the provider config
            self._raise_for_provider_error_status(response=response, provider_config=video_content_provider_config)
            return await video_content_provider_config.async_transform_video_content_response(
                raw_response=response,
                logging_obj=logging_obj,
                client=async_httpx_client,
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_content_provider_config,
            )

    def video_remix_handler(
        self,
        video_id: str,
        prompt: str,
        video_remix_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        _is_async: bool = False,
        client: object | None = None,
        api_key: str | None = None,
    ):
        """
        Handler for video remix requests.
        When _is_async=True, returns a coroutine instead of making the call directly.
        """
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_video_remix_handler(
                video_id=video_id,
                prompt=prompt,
                video_remix_provider_config=video_remix_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
                api_key=api_key,
            )

        # For sync calls, use sync HTTP client directly (like video_generation does)
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = video_remix_provider_config.validate_environment(
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_remix_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: dict[str, object]  # mutable-ok: the callee's own dict
        url, data = video_remix_provider_config.transform_video_remix_request(
            video_id=video_id,
            prompt=prompt,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            extra_body=extra_body,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
                "video_id": video_id,
            },
        )

        try:
            response: Final = sync_httpx_client.post(
                url=url,
                headers=headers,
                json=data,
                timeout=timeout,
            )

            return read_create_answer(
                lambda: video_remix_provider_config.transform_video_remix_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                )
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_remix_provider_config,
            )

    async def async_video_remix_handler(
        self,
        video_id: str,
        prompt: str,
        video_remix_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        client: object | None = None,
        api_key: str | None = None,
    ):
        """
        Async version of the video remix handler.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            video_remix_provider_config.validate_environment,
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_remix_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: dict[str, object]  # mutable-ok: the callee's own dict
        url, data = video_remix_provider_config.transform_video_remix_request(
            video_id=video_id,
            prompt=prompt,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            extra_body=extra_body,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
                "video_id": video_id,
            },
        )

        try:
            response: Final = await async_httpx_client.post(
                url=url,
                headers=headers,
                json=data,
                timeout=timeout,
            )

            return read_create_answer(
                lambda: video_remix_provider_config.transform_video_remix_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                )
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_remix_provider_config,
            )

    def video_create_character_handler(
        self,
        name: str,
        video: FileTypes,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | None = None,
        _is_async: bool = False,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if _is_async:
            return self.async_video_create_character_handler(
                name=name,
                video=video,
                video_provider_config=video_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                api_key=api_key,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = video_provider_config.validate_environment(
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        (
            url,
            files_list,
        ) = video_provider_config.transform_video_create_character_request(
            name=name,
            video=video,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        logging_obj.pre_call(
            input=name,
            api_key="",
            additional_args={
                "complete_input_dict": {"name": name},
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(
                url=url,
                headers=headers,
                files=files_list,
                timeout=timeout,
            )
            response.raise_for_status()
            return read_create_answer(
                lambda: video_provider_config.transform_video_create_character_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                )
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    async def async_video_create_character_handler(
        self,
        name: str,
        video: FileTypes,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | None = None,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            video_provider_config.validate_environment,
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        (
            url,
            files_list,
        ) = video_provider_config.transform_video_create_character_request(
            name=name,
            video=video,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        logging_obj.pre_call(
            input=name,
            api_key="",
            additional_args={
                "complete_input_dict": {"name": name},
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.post(
                url=url,
                headers=headers,
                files=files_list,
                timeout=timeout,
            )
            response.raise_for_status()
            return read_create_answer(
                lambda: video_provider_config.transform_video_create_character_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                )
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    def video_get_character_handler(
        self,
        character_id: str,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | None = None,
        _is_async: bool = False,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if _is_async:
            return self.async_video_get_character_handler(
                character_id=character_id,
                video_provider_config=video_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                api_key=api_key,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = video_provider_config.validate_environment(
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        url, params = video_provider_config.transform_video_get_character_request(
            character_id=character_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        logging_obj.pre_call(
            input=character_id,
            api_key="",
            additional_args={"api_base": url, "headers": headers},
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=params)
            response.raise_for_status()
            return video_provider_config.transform_video_get_character_response(
                raw_response=response,
                logging_obj=logging_obj,
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    async def async_video_get_character_handler(
        self,
        character_id: str,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | None = None,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            video_provider_config.validate_environment,
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        url, params = video_provider_config.transform_video_get_character_request(
            character_id=character_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        logging_obj.pre_call(
            input=character_id,
            api_key="",
            additional_args={"api_base": url, "headers": headers},
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=params)
            response.raise_for_status()
            return video_provider_config.transform_video_get_character_response(
                raw_response=response,
                logging_obj=logging_obj,
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    def video_edit_handler(
        self,
        prompt: str,
        video_id: str,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        video_file: FileContent | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        _is_async: bool = False,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if _is_async:
            return self.async_video_edit_handler(
                prompt=prompt,
                video_id=video_id,
                video_file=video_file,
                video_provider_config=video_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
                api_key=api_key,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = video_provider_config.validate_environment(
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        prefetched_source_data = None
        prefetch_params: Final = video_provider_config.get_video_edit_prefetch_params(
            video_id=video_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )
        if prefetch_params is not None:
            prefetch_body: dict[str, object]  # mutable-ok: the callee's own dict
            prefetch_url, prefetch_body = prefetch_params
            try:
                prefetch_resp: Final = sync_httpx_client.post(
                    url=prefetch_url,
                    headers=headers,
                    json=prefetch_body,
                    timeout=timeout,
                )
                prefetch_resp.raise_for_status()
            except Exception as e:
                raise self._handle_error(e=e, provider_config=video_provider_config)
            prefetched_source_data = _DECODED_JSON.validate_python(prefetch_resp.json())

        try:
            url, data, files = video_provider_config.transform_video_edit_request(
                prompt=prompt,
                video_id=video_id,
                video_file=video_file,
                api_base=api_base,
                litellm_params=litellm_params,
                headers=headers,
                extra_body=extra_body,
                prefetched_source_data=prefetched_source_data,  # pyright: ignore[reportArgumentType]  # raw, as on main
            )

            logging_obj.pre_call(
                input=prompt,
                api_key="",
                additional_args={
                    "complete_input_dict": data,
                    "api_base": url,
                    "headers": headers,
                    "video_id": video_id,
                },
            )

            response: Final = (
                sync_httpx_client.post(url=url, headers=headers, data=data, files=files, timeout=timeout)
                if files
                else sync_httpx_client.post(url=url, headers=headers, json=data, timeout=timeout)
            )
            response.raise_for_status()
            return read_create_answer(
                lambda: video_provider_config.transform_video_edit_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                    request_data=data,
                )
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    async def async_video_edit_handler(
        self,
        prompt: str,
        video_id: str,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        video_file: FileContent | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            video_provider_config.validate_environment,
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        prefetched_source_data = None
        prefetch_params: Final = video_provider_config.get_video_edit_prefetch_params(
            video_id=video_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )
        if prefetch_params is not None:
            prefetch_body: dict[str, object]  # mutable-ok: the callee's own dict
            prefetch_url, prefetch_body = prefetch_params
            try:
                prefetch_resp: Final = await async_httpx_client.post(
                    url=prefetch_url,
                    headers=headers,
                    json=prefetch_body,
                    timeout=timeout,
                )
                prefetch_resp.raise_for_status()
            except Exception as e:
                raise self._handle_error(e=e, provider_config=video_provider_config)
            prefetched_source_data = _DECODED_JSON.validate_python(prefetch_resp.json())

        try:
            url, data, files = video_provider_config.transform_video_edit_request(
                prompt=prompt,
                video_id=video_id,
                video_file=video_file,
                api_base=api_base,
                litellm_params=litellm_params,
                headers=headers,
                extra_body=extra_body,
                prefetched_source_data=prefetched_source_data,  # pyright: ignore[reportArgumentType]  # raw, as on main
            )

            logging_obj.pre_call(
                input=prompt,
                api_key="",
                additional_args={
                    "complete_input_dict": data,
                    "api_base": url,
                    "headers": headers,
                    "video_id": video_id,
                },
            )

            response: Final = await (
                async_httpx_client.post(url=url, headers=headers, data=data, files=files, timeout=timeout)
                if files
                else async_httpx_client.post(url=url, headers=headers, json=data, timeout=timeout)
            )
            response.raise_for_status()
            return read_create_answer(
                lambda: video_provider_config.transform_video_edit_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                    request_data=data,
                )
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    def video_extension_handler(
        self,
        prompt: str,
        video_id: str,
        seconds: str,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        _is_async: bool = False,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if _is_async:
            return self.async_video_extension_handler(
                prompt=prompt,
                video_id=video_id,
                seconds=seconds,
                video_provider_config=video_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
                api_key=api_key,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = video_provider_config.validate_environment(
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        url, data = video_provider_config.transform_video_extension_request(
            prompt=prompt,
            video_id=video_id,
            seconds=seconds,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            extra_body=extra_body,
        )

        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
                "video_id": video_id,
            },
        )

        try:
            response: Final = sync_httpx_client.post(
                url=url,
                headers=headers,
                json=data,
                timeout=timeout,
            )
            response.raise_for_status()
            return read_create_answer(
                lambda: video_provider_config.transform_video_extension_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                )
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    async def async_video_extension_handler(
        self,
        prompt: str,
        video_id: str,
        seconds: str,
        video_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        client: object | None = None,
        api_key: str | None = None,
    ):
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            video_provider_config.validate_environment,
            api_key=api_key or str_param(litellm_params, "api_key"),
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        url, data = video_provider_config.transform_video_extension_request(
            prompt=prompt,
            video_id=video_id,
            seconds=seconds,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            extra_body=extra_body,
        )

        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": url,
                "headers": headers,
                "video_id": video_id,
            },
        )

        try:
            response: Final = await async_httpx_client.post(
                url=url,
                headers=headers,
                json=data,
                timeout=timeout,
            )
            response.raise_for_status()
            return read_create_answer(
                lambda: video_provider_config.transform_video_extension_response(
                    raw_response=response,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                )
            )
        except Exception as e:
            raise self._handle_error(e=e, provider_config=video_provider_config)

    def video_list_handler(
        self,
        after: str | None,
        limit: int | None,
        order: str | None,
        video_list_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | None = None,
        _is_async: bool = False,
        client: object | None = None,
        api_key: str | None = None,
    ):
        """
        Handler for video list requests.
        """
        if _is_async:
            return self.async_video_list_handler(
                after=after,
                limit=limit,
                order=order,
                video_list_provider_config=video_list_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_query=extra_query,
                timeout=timeout,
                client=client,
                api_key=api_key,
            )
        else:
            # For sync calls, we'll use the async handler in a sync context
            import asyncio

            return asyncio.run(
                self.async_video_list_handler(
                    after=after,
                    limit=limit,
                    order=order,
                    video_list_provider_config=video_list_provider_config,
                    custom_llm_provider=custom_llm_provider,
                    litellm_params=litellm_params,
                    logging_obj=logging_obj,
                    extra_headers=extra_headers,
                    extra_query=extra_query,
                    timeout=timeout,
                    client=client,
                )
            )

    async def async_video_list_handler(
        self,
        after: str | None,
        limit: int | None,
        order: str | None,
        video_list_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | None = None,
        client: object | None = None,
        api_key: str | None = None,
    ):
        """
        Async version of the video list handler.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            video_list_provider_config.validate_environment,
            api_key=api_key,
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_list_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = video_list_provider_config.transform_video_list_request(
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            after=after,
            limit=limit,
            order=order,
            extra_query=extra_query,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
            },
        )

        try:
            response: Final = await async_httpx_client.get(
                url=url,
                headers=headers,
                params=params,
            )

            self._raise_for_provider_error_status(response=response, provider_config=video_list_provider_config)
            return video_list_provider_config.transform_video_list_response(
                raw_response=response,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_list_provider_config,
            )

    def video_status_handler(
        self,
        video_id: str,
        video_status_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        _is_async: bool = False,
        client: object | None = None,
        api_key: str | None = None,
    ):
        """
        Handler for video status requests.
        When _is_async=True, returns a coroutine instead of making the call directly.
        """
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_video_status_handler(
                video_id=video_id,
                video_status_provider_config=video_status_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
                api_key=api_key,
            )

        # For sync calls, use sync HTTP client directly (like video_generation does)
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = video_status_provider_config.validate_environment(
            api_key=api_key,
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_status_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: dict[str, object]  # mutable-ok: the callee's own dict
        (
            url,
            data,
        ) = video_status_provider_config.transform_video_status_retrieve_request(
            video_id=video_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "video_id": video_id,
                "data": data,
            },
        )

        try:
            # Use POST if data is provided (e.g., Vertex AI fetchPredictOperation)
            # Otherwise use GET (e.g., OpenAI video status)
            if data:
                response = sync_httpx_client.post(
                    url=url,
                    headers=headers,
                    json=data,
                )
            else:
                response = sync_httpx_client.get(
                    url=url,
                    headers=headers,
                )

            self._raise_for_provider_error_status(response=response, provider_config=video_status_provider_config)
            return video_status_provider_config.transform_video_status_retrieve_response(
                raw_response=response,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                client=sync_httpx_client,
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_status_provider_config,
            )

    async def async_video_status_handler(
        self,
        video_id: str,
        video_status_provider_config: BaseVideoConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | None = None,
        client: object | None = None,
        api_key: str | None = None,
    ):
        """
        Async version of the video status handler.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=custom_llm_provider,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            video_status_provider_config.validate_environment,
            api_key=api_key,
            headers=extra_headers or {},
            model="",
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = video_status_provider_config.get_complete_url(
            model="",
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: dict[str, object]  # mutable-ok: the callee's own dict
        (
            url,
            data,
        ) = video_status_provider_config.transform_video_status_retrieve_request(
            video_id=video_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "video_id": video_id,
                "data": data,
            },
        )

        try:
            # Use POST if data is provided (e.g., Vertex AI fetchPredictOperation)
            # Otherwise use GET (e.g., OpenAI video status)
            if data:
                response = await async_httpx_client.post(
                    url=url,
                    headers=headers,
                    json=data,
                )
            else:
                response = await async_httpx_client.get(
                    url=url,
                    headers=headers,
                )
            self._raise_for_provider_error_status(response=response, provider_config=video_status_provider_config)
            return await video_status_provider_config.async_transform_video_status_retrieve_response(
                raw_response=response,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                client=async_httpx_client,
            )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=video_status_provider_config,
            )

    ###### CONTAINER HANDLER ######
    def container_create_handler(
        self,
        name: str,
        container_create_request_params: dict[str, object],
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> Union["ContainerObject", Coroutine[object, object, "ContainerObject"]]:
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_container_create_handler(
                name=name,
                container_create_request_params=container_create_request_params,
                container_provider_config=container_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
            )

        # For sync calls, use sync HTTP client
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        # Validate environment and get headers
        headers: Final = container_provider_config.validate_environment(
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        # Add Content-Type header for JSON requests
        headers["Content-Type"] = "application/json"

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: Final = container_provider_config.transform_container_create_request(
            name=name,
            container_create_optional_request_params=container_create_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=name,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(
                url=api_base,
                headers=headers,
                json=data,
                timeout=timeout,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return read_create_answer(
            lambda: container_provider_config.transform_container_create_response(
                raw_response=response,
                logging_obj=logging_obj,
            )
        )

    async def async_container_create_handler(
        self,
        name: str,
        container_create_request_params: dict[str, object],
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> "ContainerObject":
        # For async calls, use async HTTP client
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.OPENAI,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        # Validate environment and get headers
        headers: Final = await asyncio.to_thread(
            container_provider_config.validate_environment,
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        # Add Content-Type header for JSON requests
        headers["Content-Type"] = "application/json"

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        data: Final = container_provider_config.transform_container_create_request(
            name=name,
            container_create_optional_request_params=container_create_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=name,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.post(
                url=api_base,
                headers=headers,
                json=data,
                timeout=timeout,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return read_create_answer(
            lambda: container_provider_config.transform_container_create_response(
                raw_response=response,
                logging_obj=logging_obj,
            )
        )

    def container_list_handler(
        self,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> Union["ContainerListResponse", Coroutine[object, object, "ContainerListResponse"]]:
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_container_list_handler(
                container_provider_config=container_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                after=after,
                limit=limit,
                order=order,
                extra_headers=extra_headers,
                extra_query=extra_query,
                timeout=timeout,
                client=client,
            )

        # For sync calls, use sync HTTP client
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        # Validate environment and get headers
        headers: Final = container_provider_config.validate_environment(
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        url, params = container_provider_config.transform_container_list_request(
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            after=after,
            limit=limit,
            order=order,
            extra_query=extra_query,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
            },
        )

        try:
            response: Final = sync_httpx_client.get(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_list_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_container_list_handler(
        self,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> "ContainerListResponse":
        # For async calls, use async HTTP client
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.OPENAI,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        # Validate environment and get headers
        headers: Final = await asyncio.to_thread(
            container_provider_config.validate_environment,
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        url, params = container_provider_config.transform_container_list_request(
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            after=after,
            limit=limit,
            order=order,
            extra_query=extra_query,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
            },
        )

        try:
            response: Final = await async_httpx_client.get(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_list_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def container_retrieve_handler(
        self,
        container_id: str,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> Union["ContainerObject", Coroutine[object, object, "ContainerObject"]]:
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_container_retrieve_handler(
                container_id=container_id,
                container_provider_config=container_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_query=extra_query,
                timeout=timeout,
                client=client,
            )

        # For sync calls, use sync HTTP client
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        # Validate environment and get headers
        headers: Final = container_provider_config.validate_environment(
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = container_provider_config.transform_container_retrieve_request(
            container_id=container_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Add any extra query parameters
        if extra_query:
            params.update(extra_query)

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
                "container_id": container_id,
            },
        )

        try:
            response: Final = sync_httpx_client.get(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_retrieve_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_container_retrieve_handler(
        self,
        container_id: str,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> "ContainerObject":
        # For async calls, use async HTTP client
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.OPENAI,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        # Validate environment and get headers
        headers: Final = await asyncio.to_thread(
            container_provider_config.validate_environment,
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = container_provider_config.transform_container_retrieve_request(
            container_id=container_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Add any extra query parameters
        if extra_query:
            params.update(extra_query)

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
                "container_id": container_id,
            },
        )

        try:
            response: Final = await async_httpx_client.get(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_retrieve_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def container_delete_handler(
        self,
        container_id: str,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> Union["DeleteContainerResult", Coroutine[object, object, "DeleteContainerResult"]]:
        if _is_async:
            # Return the async coroutine if called with _is_async=True
            return self.async_container_delete_handler(
                container_id=container_id,
                container_provider_config=container_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_query=extra_query,
                timeout=timeout,
                client=client,
            )

        # For sync calls, use sync HTTP client
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        # Validate environment and get headers
        headers: Final = container_provider_config.validate_environment(
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = container_provider_config.transform_container_delete_request(
            container_id=container_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Add any extra query parameters
        if extra_query:
            params.update(extra_query)

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
                "container_id": container_id,
            },
        )

        try:
            response: Final = sync_httpx_client.delete(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_delete_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_container_delete_handler(
        self,
        container_id: str,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> "DeleteContainerResult":
        # For async calls, use async HTTP client
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.OPENAI,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        # Validate environment and get headers
        headers: Final = await asyncio.to_thread(
            container_provider_config.validate_environment,
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for the request
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        params: dict[str, object]  # mutable-ok: the callee's own dict
        url, params = container_provider_config.transform_container_delete_request(
            container_id=container_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Add any extra query parameters
        if extra_query:
            params.update(extra_query)

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
                "container_id": container_id,
            },
        )

        try:
            response: Final = await async_httpx_client.delete(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_delete_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def container_file_list_handler(
        self,
        container_id: str,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> Union["ContainerFileListResponse", Coroutine[object, object, "ContainerFileListResponse"]]:
        if _is_async:
            return self.async_container_file_list_handler(
                container_id=container_id,
                container_provider_config=container_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                after=after,
                limit=limit,
                order=order,
                extra_headers=extra_headers,
                extra_query=extra_query,
                timeout=timeout,
                client=client,
            )

        # For sync calls, use sync HTTP client
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        # Validate environment and get headers
        headers: Final = container_provider_config.validate_environment(
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for container files
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        url, params = container_provider_config.transform_container_file_list_request(
            container_id=container_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            after=after,
            limit=limit,
            order=order,
            extra_query=extra_query,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
            },
        )

        try:
            response: Final = sync_httpx_client.get(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_file_list_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_container_file_list_handler(
        self,
        container_id: str,
        container_provider_config: "BaseContainerConfig",
        litellm_params: GenericLiteLLMParams,
        logging_obj: "LiteLLMLoggingObj",
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout = 600,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> "ContainerFileListResponse":
        # For async calls, use async HTTP client
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.OPENAI,
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        # Validate environment and get headers
        headers: Final = await asyncio.to_thread(
            container_provider_config.validate_environment,
            headers=extra_headers or {},
            api_key=str_param(litellm_params, "api_key"),
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        # Get the complete URL for container files
        api_base: Final = container_provider_config.get_complete_url(
            api_base=str_param(litellm_params, "api_base"),
            litellm_params=dict(litellm_params),
        )

        # Transform the request using the provider config
        url, params = container_provider_config.transform_container_file_list_request(
            container_id=container_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
            after=after,
            limit=limit,
            order=order,
            extra_query=extra_query,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": params,
            },
        )

        try:
            response: Final = await async_httpx_client.get(
                url=url,
                headers=headers,
                params=params or None,
            )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=container_provider_config,
            )
        raise_for_error_status(
            response=response,
            container_provider_config=container_provider_config,
        )
        return container_provider_config.transform_container_file_list_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    ###### VECTOR STORE HANDLER ######
    @staticmethod
    def _pre_call_direct_vector_store_search(
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str,
        vector_store_id: str,
        query: str | Sequence[str],
    ) -> None:
        """Direct providers have no HTTP request to echo, and an empty api_base makes the debug
        logger fall back to dumping model_call_details, which holds stored provider credentials."""
        endpoint: Final = f"{custom_llm_provider}://{vector_store_id}"
        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "query": query,
                "vector_store_id": vector_store_id,
                "api_base": endpoint,
                "request_str": f"direct vector store search: {endpoint}",
            },
        )

    async def async_vector_store_search_handler(
        self,
        vector_store_id: str,
        query: str | list[str],
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        embedding_executor: VectorStoreEmbeddingExecutor | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreSearchResponse:
        if isinstance(vector_store_provider_config, BaseDirectVectorStoreConfig):
            self._pre_call_direct_vector_store_search(
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                vector_store_id=vector_store_id,
                query=query,
            )
            return await vector_store_provider_config.aexecute_search_vector_store_request(
                vector_store_id=vector_store_id,
                query=query,
                vector_store_search_optional_params=vector_store_search_optional_params,
                litellm_logging_obj=logging_obj,
                litellm_params=dict(litellm_params),
                embedding_executor=embedding_executor,
                timeout=timeout,
            )

        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params={
                    "ssl_verify": litellm_params.get("ssl_verify", None),
                    **vector_store_provider_config.get_async_httpx_client_params(),
                },
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(
            vector_store_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = await run_off_loop_if_aws(
            vector_store_provider_config,
            vector_store_provider_config.get_complete_url,
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        async def lookup(url: str, lookup_headers: Mapping[str, object]) -> httpx.Response:
            try:
                return await _asend_with_goaway_retry(
                    partial(
                        async_httpx_client.get,
                        url,
                        headers=dict(lookup_headers),
                        timeout=timeout,
                    )
                )
            except httpx.TimeoutException:
                raise _vector_store_search_timeout(vector_store_provider_config) from None
            except (httpx.TransportError, TypeError, UnicodeEncodeError) as e:
                raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        search_params: Final = await vector_store_provider_config.aresolve_search_params(
            vector_store_id=vector_store_id,
            vector_store_search_optional_params=vector_store_search_optional_params,
            api_base=api_base,
            litellm_params=MappingProxyType(dict(litellm_params, timeout=timeout)),
            headers=headers,
            get=lookup,
        )
        search_embedding_executor: Final = EmbedOnceExecutor(
            BaseQueryEmbeddingVectorStoreConfig.query_embedding_executor(embedding_executor, None)
        )

        async def send(
            params: VectorStoreSearchOptionalRequestParams, request_timeout: float | httpx.Timeout | None = timeout
        ) -> httpx.Response:
            if isinstance(vector_store_provider_config, BaseQueryEmbeddingVectorStoreConfig):
                (
                    url,
                    request_body,
                ) = await vector_store_provider_config.atransform_search_vector_store_request(
                    vector_store_id=vector_store_id,
                    query=query,
                    vector_store_search_optional_params=params,
                    api_base=api_base,
                    litellm_logging_obj=logging_obj,
                    litellm_params=MappingProxyType(dict(litellm_params, timeout=timeout)),
                    extra_body=extra_body,
                    embedding_executor=search_embedding_executor,
                )
            else:
                (
                    url,
                    request_body,
                ) = await vector_store_provider_config.atransform_search_vector_store_request(
                    vector_store_id=vector_store_id,
                    query=query,
                    vector_store_search_optional_params=params,
                    api_base=api_base,
                    litellm_logging_obj=logging_obj,
                    litellm_params=dict(litellm_params),
                    extra_body=extra_body,
                )
            signed_headers, signed_json_body = await run_off_loop_if_aws(
                vector_store_provider_config,
                vector_store_provider_config.sign_request,
                headers=headers,
                optional_params={**dict(litellm_params), **(params or {})},
                request_data=request_body,
                api_base=url,
            )

            logging_obj.pre_call(
                input="",
                api_key="",
                additional_args={
                    "complete_input_dict": request_body,
                    "api_base": api_base,
                    "headers": signed_headers,
                },
            )

            request_data: Final = json.dumps(request_body) if signed_json_body is None else signed_json_body

            try:
                return await _asend_with_goaway_retry(
                    partial(
                        async_httpx_client.post,
                        url=url,
                        headers=signed_headers,
                        data=request_data,
                        timeout=request_timeout,
                    )
                )
            except httpx.TimeoutException:
                raise _vector_store_search_timeout(vector_store_provider_config) from None
            except httpx.HTTPStatusError:
                raise
            except Exception as e:
                raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        search_started: Final = time.monotonic()
        try:
            response: Final = await send(search_params)
        except httpx.HTTPStatusError as rejection:
            retry_params: Final = self._vector_store_search_retry_params(
                rejection, vector_store_provider_config, search_params, litellm_params
            )
            try:
                retry_response: Final = await send(retry_params)
            except httpx.HTTPStatusError as retry_rejection:
                raise self._handle_error(e=retry_rejection, provider_config=vector_store_provider_config) from None
            return vector_store_provider_config.transform_search_vector_store_response(
                response=retry_response,
                litellm_logging_obj=logging_obj,
            )

        return await _asearch_with_follow_up(
            vector_store_provider_config,
            _follow_up_send(send, timeout, search_started),
            search_params,
            response,
            logging_obj,
        )

    def _vector_store_search_retry_params(
        self,
        rejection: httpx.HTTPStatusError,
        vector_store_provider_config: BaseVectorStoreConfig,
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        litellm_params: GenericLiteLLMParams,
    ) -> VectorStoreSearchOptionalRequestParams:
        recovery: Final = vector_store_provider_config.recover_rejected_search(
            rejection.response, vector_store_search_optional_params, MappingProxyType(dict(litellm_params))
        )
        if isinstance(recovery, BaseLLMException):
            raise recovery from None
        if recovery is None:
            raise self._handle_error(e=rejection, provider_config=vector_store_provider_config)
        return recovery

    def vector_store_search_handler(
        self,
        vector_store_id: str,
        query: str | list[str],
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        embedding_executor: VectorStoreEmbeddingExecutor | None = None,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreSearchResponse | Coroutine[object, object, VectorStoreSearchResponse]:
        if _is_async:
            return self.async_vector_store_search_handler(
                vector_store_id=vector_store_id,
                query=query,
                vector_store_search_optional_params=vector_store_search_optional_params,
                vector_store_provider_config=vector_store_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                embedding_executor=embedding_executor,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
            )

        if isinstance(vector_store_provider_config, BaseDirectVectorStoreConfig):
            self._pre_call_direct_vector_store_search(
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                vector_store_id=vector_store_id,
                query=query,
            )
            return vector_store_provider_config.execute_search_vector_store_request(
                vector_store_id=vector_store_id,
                query=query,
                vector_store_search_optional_params=vector_store_search_optional_params,
                litellm_logging_obj=logging_obj,
                litellm_params=dict(litellm_params),
                embedding_executor=embedding_executor,
                timeout=timeout,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = vector_store_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        def lookup(url: str, lookup_headers: Mapping[str, object]) -> httpx.Response:
            try:
                return _send_with_goaway_retry(
                    partial(
                        sync_httpx_client.get,
                        url,
                        headers=dict(lookup_headers),
                        timeout=timeout,
                    )
                )
            except httpx.TimeoutException:
                raise _vector_store_search_timeout(vector_store_provider_config) from None
            except (httpx.TransportError, TypeError, UnicodeEncodeError) as e:
                raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        search_params: Final = vector_store_provider_config.resolve_search_params(
            vector_store_id=vector_store_id,
            vector_store_search_optional_params=vector_store_search_optional_params,
            api_base=api_base,
            litellm_params=MappingProxyType(dict(litellm_params, timeout=timeout)),
            headers=headers,
            get=lookup,
        )
        search_embedding_executor: Final = EmbedOnceExecutor(
            BaseQueryEmbeddingVectorStoreConfig.query_embedding_executor(embedding_executor, None)
        )

        def send(
            params: VectorStoreSearchOptionalRequestParams, request_timeout: float | httpx.Timeout | None = timeout
        ) -> httpx.Response:
            if isinstance(vector_store_provider_config, BaseQueryEmbeddingVectorStoreConfig):
                (
                    url,
                    request_body,
                ) = vector_store_provider_config.transform_search_vector_store_request(
                    vector_store_id=vector_store_id,
                    query=query,
                    vector_store_search_optional_params=params,
                    api_base=api_base,
                    litellm_logging_obj=logging_obj,
                    litellm_params=MappingProxyType(dict(litellm_params, timeout=timeout)),
                    extra_body=extra_body,
                    embedding_executor=search_embedding_executor,
                )
            else:
                (
                    url,
                    request_body,
                ) = vector_store_provider_config.transform_search_vector_store_request(
                    vector_store_id=vector_store_id,
                    query=query,
                    vector_store_search_optional_params=params,
                    api_base=api_base,
                    litellm_logging_obj=logging_obj,
                    litellm_params=dict(litellm_params),
                    extra_body=extra_body,
                )

            signed_headers, signed_json_body = vector_store_provider_config.sign_request(
                headers=headers,
                optional_params={**dict(litellm_params), **(params or {})},
                request_data=request_body,
                api_base=url,
            )

            logging_obj.pre_call(
                input="",
                api_key="",
                additional_args={
                    "complete_input_dict": request_body,
                    "api_base": api_base,
                    "headers": signed_headers,
                },
            )

            request_data: Final = json.dumps(request_body) if signed_json_body is None else signed_json_body

            try:
                return _send_with_goaway_retry(
                    partial(
                        sync_httpx_client.post,
                        url=url,
                        headers=signed_headers,
                        data=request_data,
                        timeout=request_timeout,
                    )
                )
            except httpx.TimeoutException:
                raise _vector_store_search_timeout(vector_store_provider_config) from None
            except httpx.HTTPStatusError:
                raise
            except Exception as e:
                raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        search_started: Final = time.monotonic()
        try:
            response: Final = send(search_params)
        except httpx.HTTPStatusError as rejection:
            retry_params: Final = self._vector_store_search_retry_params(
                rejection, vector_store_provider_config, search_params, litellm_params
            )
            try:
                retry_response: Final = send(retry_params)
            except httpx.HTTPStatusError as retry_rejection:
                raise self._handle_error(e=retry_rejection, provider_config=vector_store_provider_config) from None
            return vector_store_provider_config.transform_search_vector_store_response(
                response=retry_response,
                litellm_logging_obj=logging_obj,
            )

        return _search_with_follow_up(
            vector_store_provider_config,
            _follow_up_send(send, timeout, search_started),
            search_params,
            response,
            logging_obj,
        )

    async def async_vector_store_create_handler(
        self,
        vector_store_create_optional_params: VectorStoreCreateOptionalRequestParams,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreCreateResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        vector_store_provider_config.validate_create_vector_store()

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            vector_store_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_body,
        ) = vector_store_provider_config.transform_create_vector_store_request(
            vector_store_create_optional_params=vector_store_create_optional_params,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        return vector_store_provider_config.transform_create_vector_store_response(
            response=response,
        )

    def vector_store_create_handler(
        self,
        vector_store_create_optional_params: VectorStoreCreateOptionalRequestParams,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreCreateResponse | Coroutine[object, object, VectorStoreCreateResponse]:
        if _is_async:
            return self.async_vector_store_create_handler(
                vector_store_create_optional_params=vector_store_create_optional_params,
                vector_store_provider_config=vector_store_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        vector_store_provider_config.validate_create_vector_store()

        headers: Final[dict[str, object]] = vector_store_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_body,
        ) = vector_store_provider_config.transform_create_vector_store_request(
            vector_store_create_optional_params=vector_store_create_optional_params,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json=request_body)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        return vector_store_provider_config.transform_create_vector_store_response(
            response=response,
        )

    async def async_vector_store_retrieve_handler(
        self,
        vector_store_id: str,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreCreateResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            vector_store_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        encoded_vector_store_id: Final = encode_url_path_segment(vector_store_id, field_name="vector_store_id")
        url: Final = vector_store_provider_config.get_vector_store_url(api_base, encoded_vector_store_id)

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_provider_config)
        return vector_store_provider_config.transform_create_vector_store_response(
            response=response,
        )

    def vector_store_retrieve_handler(
        self,
        vector_store_id: str,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreCreateResponse | Coroutine[object, object, VectorStoreCreateResponse]:
        if _is_async:
            return self.async_vector_store_retrieve_handler(
                vector_store_id=vector_store_id,
                vector_store_provider_config=vector_store_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = vector_store_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        encoded_vector_store_id: Final = encode_url_path_segment(vector_store_id, field_name="vector_store_id")
        url: Final = vector_store_provider_config.get_vector_store_url(api_base, encoded_vector_store_id)

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_provider_config)
        return vector_store_provider_config.transform_create_vector_store_response(
            response=response,
        )

    async def async_vector_store_list_handler(
        self,
        after: str | None,
        before: str | None,
        limit: int | None,
        order: str | None,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> object:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            vector_store_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url: Final = vector_store_provider_config.get_vector_store_list_url(api_base)

        params: Final[dict[str, object]] = {}
        if after is not None:
            params["after"] = after
        if before is not None:
            params["before"] = before
        if limit is not None:
            params["limit"] = limit
        if order is not None:
            params["order"] = order

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": api_base,
                "headers": headers,
                "params": params,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_provider_config)
        return _DECODED_JSON.validate_python(response.json())

    def vector_store_list_handler(
        self,
        after: str | None,
        before: str | None,
        limit: int | None,
        order: str | None,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> object | Coroutine[object, object, object]:
        if _is_async:
            return self.async_vector_store_list_handler(
                after=after,
                before=before,
                limit=limit,
                order=order,
                vector_store_provider_config=vector_store_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = vector_store_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        url: Final = vector_store_provider_config.get_vector_store_list_url(api_base)

        params: Final[dict[str, object]] = {}
        if after is not None:
            params["after"] = after
        if before is not None:
            params["before"] = before
        if limit is not None:
            params["limit"] = limit
        if order is not None:
            params["order"] = order

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": api_base,
                "headers": headers,
                "params": params,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_provider_config)
        return _DECODED_JSON.validate_python(response.json())

    async def async_vector_store_update_handler(
        self,
        vector_store_id: str,
        vector_store_update_optional_params: VectorStoreCreateOptionalRequestParams,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreCreateResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            vector_store_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        encoded_vector_store_id: Final = encode_url_path_segment(vector_store_id, field_name="vector_store_id")
        url: Final = vector_store_provider_config.get_vector_store_url(api_base, encoded_vector_store_id)

        request_body: Final[dict[str, object]] = dict(vector_store_update_optional_params)
        metadata: Final = vector_store_update_optional_params.get("metadata")

        # Clean metadata to only include string values (OpenAI requirement)
        if metadata is not None:
            from litellm.utils import add_openai_metadata

            request_body["metadata"] = add_openai_metadata(metadata)

        if extra_body:
            request_body.update(extra_body)

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        return vector_store_provider_config.transform_create_vector_store_response(
            response=response,
        )

    def vector_store_update_handler(
        self,
        vector_store_id: str,
        vector_store_update_optional_params: VectorStoreCreateOptionalRequestParams,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreCreateResponse | Coroutine[object, object, VectorStoreCreateResponse]:
        if _is_async:
            return self.async_vector_store_update_handler(
                vector_store_id=vector_store_id,
                vector_store_update_optional_params=vector_store_update_optional_params,
                vector_store_provider_config=vector_store_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = vector_store_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        encoded_vector_store_id: Final = encode_url_path_segment(vector_store_id, field_name="vector_store_id")
        url: Final = vector_store_provider_config.get_vector_store_url(api_base, encoded_vector_store_id)

        request_body: Final[dict[str, object]] = dict(vector_store_update_optional_params)
        metadata: Final = vector_store_update_optional_params.get("metadata")

        # Clean metadata to only include string values (OpenAI requirement)
        if metadata is not None:
            from litellm.utils import add_openai_metadata

            request_body["metadata"] = add_openai_metadata(metadata)

        if extra_body:
            request_body.update(extra_body)

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json=request_body)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        return vector_store_provider_config.transform_create_vector_store_response(
            response=response,
        )

    async def async_vector_store_delete_handler(
        self,
        vector_store_id: str,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> object:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = await asyncio.to_thread(  # mutable-ok: the callee's own dict
            vector_store_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        encoded_vector_store_id: Final = encode_url_path_segment(vector_store_id, field_name="vector_store_id")
        url: Final = vector_store_provider_config.get_vector_store_url(api_base, encoded_vector_store_id)

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.delete(url=url, headers=headers, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        return _DECODED_JSON.validate_python(response.json())

    def vector_store_delete_handler(
        self,
        vector_store_id: str,
        vector_store_provider_config: BaseVectorStoreConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> object | Coroutine[object, object, object]:
        if _is_async:
            return self.async_vector_store_delete_handler(
                vector_store_id=vector_store_id,
                vector_store_provider_config=vector_store_provider_config,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = vector_store_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            litellm_params=dict(litellm_params),
        )

        encoded_vector_store_id: Final = encode_url_path_segment(vector_store_id, field_name="vector_store_id")
        url: Final = vector_store_provider_config.get_vector_store_url(api_base, encoded_vector_store_id)

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.delete(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_provider_config)

        return _DECODED_JSON.validate_python(response.json())

    #####################################################################
    ################ Vector Store Files HANDLERS ########################
    #####################################################################
    async def async_vector_store_file_create_handler(
        self,
        *,
        vector_store_id: str,
        create_request: VectorStoreFileCreateRequest,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreFileObject:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            vector_store_files_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        request_dict: Final = dict(create_request)
        if extra_body:
            request_dict.update(extra_body)

        (
            url,
            request_body,
        ) = vector_store_files_provider_config.transform_create_vector_store_file_request(
            vector_store_id=vector_store_id,
            create_request=cast(VectorStoreFileCreateRequest, request_dict),
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        return vector_store_files_provider_config.transform_create_vector_store_file_response(response=response)

    def vector_store_file_create_handler(
        self,
        *,
        vector_store_id: str,
        create_request: VectorStoreFileCreateRequest,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreFileObject | Coroutine[object, object, VectorStoreFileObject]:
        if _is_async:
            return self.async_vector_store_file_create_handler(
                vector_store_id=vector_store_id,
                create_request=create_request,
                vector_store_files_provider_config=vector_store_files_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = vector_store_files_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )

        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        request_dict: Final = dict(create_request)
        if extra_body:
            request_dict.update(extra_body)

        (
            url,
            request_body,
        ) = vector_store_files_provider_config.transform_create_vector_store_file_request(
            vector_store_id=vector_store_id,
            create_request=cast(VectorStoreFileCreateRequest, request_dict),
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        return vector_store_files_provider_config.transform_create_vector_store_file_response(response=response)

    async def async_vector_store_file_list_handler(
        self,
        *,
        vector_store_id: str,
        query_params: VectorStoreFileListQueryParams,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreFileListResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            vector_store_files_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        params_dict: Final = dict(query_params)
        if extra_query:
            params_dict.update(extra_query)

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_list_vector_store_files_request(
            vector_store_id=vector_store_id,
            query_params=cast(VectorStoreFileListQueryParams, params_dict),
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=request_params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_files_provider_config)
        return vector_store_files_provider_config.transform_list_vector_store_files_response(response=response)

    def vector_store_file_list_handler(
        self,
        *,
        vector_store_id: str,
        query_params: VectorStoreFileListQueryParams,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        extra_query: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreFileListResponse | Coroutine[object, object, VectorStoreFileListResponse]:
        if _is_async:
            return self.async_vector_store_file_list_handler(
                vector_store_id=vector_store_id,
                query_params=query_params,
                vector_store_files_provider_config=vector_store_files_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_query=extra_query,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = vector_store_files_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        params_dict: Final = dict(query_params)
        if extra_query:
            params_dict.update(extra_query)

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_list_vector_store_files_request(
            vector_store_id=vector_store_id,
            query_params=cast(VectorStoreFileListQueryParams, params_dict),
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=request_params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_files_provider_config)
        return vector_store_files_provider_config.transform_list_vector_store_files_response(response=response)

    async def async_vector_store_file_retrieve_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreFileObject:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            vector_store_files_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_retrieve_vector_store_file_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=request_params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_files_provider_config)
        return vector_store_files_provider_config.transform_retrieve_vector_store_file_response(response=response)

    def vector_store_file_retrieve_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreFileObject | Coroutine[object, object, VectorStoreFileObject]:
        if _is_async:
            return self.async_vector_store_file_retrieve_handler(
                vector_store_id=vector_store_id,
                file_id=file_id,
                vector_store_files_provider_config=vector_store_files_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = vector_store_files_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_retrieve_vector_store_file_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=request_params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_files_provider_config)
        return vector_store_files_provider_config.transform_retrieve_vector_store_file_response(response=response)

    async def async_vector_store_file_content_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreFileContentResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            vector_store_files_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_retrieve_vector_store_file_content_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=request_params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_files_provider_config)
        return vector_store_files_provider_config.transform_retrieve_vector_store_file_content_response(
            response=response
        )

    def vector_store_file_content_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreFileContentResponse | Coroutine[object, object, VectorStoreFileContentResponse]:
        if _is_async:
            return self.async_vector_store_file_content_handler(
                vector_store_id=vector_store_id,
                file_id=file_id,
                vector_store_files_provider_config=vector_store_files_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = vector_store_files_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_retrieve_vector_store_file_content_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=request_params)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        self._raise_for_provider_error_status(response=response, provider_config=vector_store_files_provider_config)
        return vector_store_files_provider_config.transform_retrieve_vector_store_file_content_response(
            response=response
        )

    async def async_vector_store_file_update_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        update_request: VectorStoreFileUpdateRequest,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreFileObject:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            vector_store_files_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        request_dict: Final = dict(update_request)
        if extra_body:
            request_dict.update(extra_body)

        (
            url,
            request_body,
        ) = vector_store_files_provider_config.transform_update_vector_store_file_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            update_request=cast(VectorStoreFileUpdateRequest, request_dict),
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        return vector_store_files_provider_config.transform_update_vector_store_file_response(response=response)

    def vector_store_file_update_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        update_request: VectorStoreFileUpdateRequest,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreFileObject | Coroutine[object, object, VectorStoreFileObject]:
        if _is_async:
            return self.async_vector_store_file_update_handler(
                vector_store_id=vector_store_id,
                file_id=file_id,
                update_request=update_request,
                vector_store_files_provider_config=vector_store_files_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = vector_store_files_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        request_dict: Final = dict(update_request)
        if extra_body:
            request_dict.update(extra_body)

        (
            url,
            request_body,
        ) = vector_store_files_provider_config.transform_update_vector_store_file_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            update_request=cast(VectorStoreFileUpdateRequest, request_dict),
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        return vector_store_files_provider_config.transform_update_vector_store_file_response(response=response)

    async def async_vector_store_file_delete_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> VectorStoreFileDeleteResponse:
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = await asyncio.to_thread(
            vector_store_files_provider_config.validate_environment,
            headers=extra_headers or {},
            litellm_params=litellm_params,
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_delete_vector_store_file_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.delete(url=url, headers=headers, params=request_params, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        return vector_store_files_provider_config.transform_delete_vector_store_file_response(response=response)

    def vector_store_file_delete_handler(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        vector_store_files_provider_config: BaseVectorStoreFilesConfig,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
    ) -> VectorStoreFileDeleteResponse | Coroutine[object, object, VectorStoreFileDeleteResponse]:
        if _is_async:
            return self.async_vector_store_file_delete_handler(
                vector_store_id=vector_store_id,
                file_id=file_id,
                vector_store_files_provider_config=vector_store_files_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = vector_store_files_provider_config.validate_environment(
            headers=extra_headers or {}, litellm_params=litellm_params
        )
        if extra_headers:
            headers.update(extra_headers)

        api_base: Final = vector_store_files_provider_config.get_complete_url(
            api_base=litellm_params.api_base,
            vector_store_id=vector_store_id,
            litellm_params=dict(litellm_params),
        )

        (
            url,
            request_params,
        ) = vector_store_files_provider_config.transform_delete_vector_store_file_request(
            vector_store_id=vector_store_id,
            file_id=file_id,
            api_base=api_base,
        )

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": request_params,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.delete(url=url, headers=headers, params=request_params, timeout=timeout)
        except Exception as e:
            raise self._handle_error(e=e, provider_config=vector_store_files_provider_config)

        return vector_store_files_provider_config.transform_delete_vector_store_file_response(response=response)

    #####################################################################
    ################ Google GenAI GENERATE CONTENT HANDLER ###########################
    #####################################################################
    @overload
    def generate_content_handler(
        self,
        model: str,
        contents: object,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        generate_content_config_dict: dict[str, object],
        tools: object,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: Mapping[str, object] | None = None,
        extra_body: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        *,
        _is_async: Literal[True],
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        system_instruction: object | None = None,
    ) -> Coroutine[object, object, "AsyncGoogleGenAIGenerateContentStreamingIterator | GenerateContentResponse"]: ...

    @overload
    def generate_content_handler(
        self,
        model: str,
        contents: object,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        generate_content_config_dict: dict[str, object],
        tools: object,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: Mapping[str, object] | None = None,
        extra_body: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        system_instruction: object | None = None,
    ) -> "_GenerateContentHandlerResult": ...

    def generate_content_handler(
        self,
        model: str,
        contents: object,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        generate_content_config_dict: dict[str, object],
        tools: object,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: Mapping[str, object] | None = None,
        extra_body: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        _is_async: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        system_instruction: object | None = None,
    ) -> "_GenerateContentHandlerResult":
        """
        Handles Google GenAI generate content requests.
        When _is_async=True, returns a coroutine instead of making the call directly.
        """
        from litellm.google_genai.streaming_iterator import (
            GoogleGenAIGenerateContentStreamingIterator,
        )
        from litellm.llms.vertex_ai.gemini.rejected_thought_signature_retry import (
            post_with_accepted_thought_signatures_sync,
            with_placeholder_native_thought_signatures,
        )

        if _is_async:
            return self.async_generate_content_handler(
                model=model,
                contents=contents,
                generate_content_provider_config=generate_content_provider_config,
                generate_content_config_dict=generate_content_config_dict,
                tools=tools,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                stream=stream,
                litellm_metadata=litellm_metadata,
                system_instruction=system_instruction,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        # Get headers and URL from the provider config
        (
            headers,
            api_base,
        ) = generate_content_provider_config.sync_get_auth_token_and_url(
            api_base=litellm_params.api_base,
            model=model,
            litellm_params=dict(litellm_params),
            stream=stream,
        )

        if extra_headers:
            headers.update(generate_content_provider_config.transform_caller_headers(extra_headers))

        # Get the request body from the provider config
        data: Final = generate_content_provider_config.transform_generate_content_request(
            model=model,
            contents=contents,
            tools=tools,
            generate_content_config_dict=generate_content_config_dict,
            system_instruction=system_instruction,
        )
        request_fields: Final = generate_content_provider_config.transform_top_level_request_fields(
            extra_body, litellm_params
        )

        if request_fields:
            data.update(request_fields)

        _log_generate_content_request(logging_obj, contents, api_base, headers, data)

        def post(body: Mapping[str, object]) -> httpx.Response:
            return sync_httpx_client.post(
                url=api_base, headers=headers, json=dict(body), timeout=timeout, stream=stream
            )

        try:
            _, response = post_with_accepted_thought_signatures_sync(
                data, with_placeholder_native_thought_signatures, None, post, logging_obj, model
            )
            if stream:
                return GoogleGenAIGenerateContentStreamingIterator(
                    response=response,
                    model=model,
                    logging_obj=logging_obj,
                    generate_content_provider_config=generate_content_provider_config,
                    litellm_metadata=litellm_metadata or {},
                    custom_llm_provider=custom_llm_provider,
                    request_body=dict(data),
                    hidden_params=_google_genai_streaming_hidden_params(
                        api_base=api_base,
                        litellm_params=litellm_params,
                        logging_obj=logging_obj,
                        response_headers=response.headers,
                    ),
                )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=generate_content_provider_config,
            )

        return generate_content_provider_config.transform_generate_content_response(
            model=model,
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_generate_content_handler(
        self,
        model: str,
        contents: object,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        generate_content_config_dict: dict[str, object],
        tools: object,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: Mapping[str, object] | None = None,
        extra_body: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: AsyncHTTPHandler | None = None,
        stream: bool = False,
        litellm_metadata: dict[str, object] | None = None,
        system_instruction: object | None = None,
    ) -> "AsyncGoogleGenAIGenerateContentStreamingIterator | GenerateContentResponse":
        """
        Async version of the generate content handler.
        Uses async HTTP client to make requests.
        """
        from litellm.google_genai.streaming_iterator import (
            AsyncGoogleGenAIGenerateContentStreamingIterator,
        )
        from litellm.llms.vertex_ai.gemini.rejected_thought_signature_retry import (
            post_with_accepted_thought_signatures_async,
            with_placeholder_native_thought_signatures,
        )

        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        # Get headers and URL from the provider config
        (
            headers,
            api_base,
        ) = await generate_content_provider_config.get_auth_token_and_url(
            model=model,
            litellm_params=dict(litellm_params),
            stream=stream,
            api_base=litellm_params.api_base,
        )

        if extra_headers:
            headers.update(generate_content_provider_config.transform_caller_headers(extra_headers))

        # Get the request body from the provider config
        data: Final = generate_content_provider_config.transform_generate_content_request(
            model=model,
            contents=contents,
            tools=tools,
            generate_content_config_dict=generate_content_config_dict,
            system_instruction=system_instruction,
        )
        request_fields: Final = generate_content_provider_config.transform_top_level_request_fields(
            extra_body, litellm_params
        )

        if request_fields:
            data.update(request_fields)

        _log_generate_content_request(logging_obj, contents, api_base, headers, data)

        async def post(body: Mapping[str, object]) -> httpx.Response:
            return await async_httpx_client.post(
                url=api_base, headers=headers, json=dict(body), timeout=timeout, stream=stream
            )

        try:
            _, response = await post_with_accepted_thought_signatures_async(
                data, with_placeholder_native_thought_signatures, None, post, logging_obj, model
            )
            if stream:
                return AsyncGoogleGenAIGenerateContentStreamingIterator(
                    response=response,
                    model=model,
                    logging_obj=logging_obj,
                    generate_content_provider_config=generate_content_provider_config,
                    litellm_metadata=litellm_metadata or {},
                    custom_llm_provider=custom_llm_provider,
                    request_body=dict(data),
                    hidden_params=_google_genai_streaming_hidden_params(
                        api_base=api_base,
                        litellm_params=litellm_params,
                        logging_obj=logging_obj,
                        response_headers=response.headers,
                    ),
                )
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=generate_content_provider_config,
            )

        return generate_content_provider_config.transform_generate_content_response(
            model=model,
            raw_response=response,
            logging_obj=logging_obj,
        )

    #####################################################################
    ################ TEXT TO SPEECH HANDLER ###########################
    #####################################################################
    def text_to_speech_handler(
        self,
        model: str,
        input: str,
        voice: str | None,
        text_to_speech_provider_config: BaseTextToSpeechConfig,
        text_to_speech_optional_params: dict,
        custom_llm_provider: str,
        litellm_params: dict,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        stream: bool = False,
    ) -> Union[
        "HttpxBinaryResponseContent",
        Coroutine[object, object, "HttpxBinaryResponseContent"],
    ]:
        """
        Handles text-to-speech requests.
        When _is_async=True, returns a coroutine instead of making the call directly.
        """
        if _is_async:
            return self.async_text_to_speech_handler(
                model=model,
                input=input,
                voice=voice,
                text_to_speech_provider_config=text_to_speech_provider_config,
                text_to_speech_optional_params=text_to_speech_optional_params,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                stream=stream,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final[dict[str, object]] = text_to_speech_provider_config.validate_environment(
            api_key=litellm_params.get("api_key"),
            headers=extra_headers or {},
            model=model,
            api_base=litellm_params.get("api_base"),
        )

        if extra_headers:
            headers.update(text_to_speech_provider_config.transform_caller_headers(extra_headers))

        api_base: Final = text_to_speech_provider_config.get_complete_url(
            model=model,
            api_base=litellm_params.get("api_base"),
            litellm_params=litellm_params,
        )

        request_data: Final = text_to_speech_provider_config.transform_text_to_speech_request(
            model=model,
            input=input,
            voice=voice,
            optional_params=text_to_speech_optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Merge provider-specific headers
        if "headers" in request_data:
            headers.update(request_data["headers"])

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": {k: v for k, v in request_data.items() if k != "headers"},
                "api_base": api_base,
                "headers": headers,
            },
        )

        should_stream: Final = stream and text_to_speech_provider_config.supports_streaming

        try:
            # Determine request body type and send appropriately
            if "dict_body" in request_data:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    json=request_data["dict_body"],
                    timeout=timeout,
                    stream=should_stream,
                )
            elif "ssml_body" in request_data:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=request_data["ssml_body"],
                    timeout=timeout,
                    stream=should_stream,
                )
            else:
                raise ValueError(
                    "No body found in request_data. Must provide one of: dict_body, ssml_body, text_body, binary_body"
                )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=text_to_speech_provider_config,
            )

        speech_response: Final = text_to_speech_provider_config.transform_text_to_speech_response(
            model=model,
            raw_response=response,
            logging_obj=logging_obj,
        )
        set_provider_response_headers_in_hidden_params(speech_response, response.headers)
        return speech_response

    async def async_text_to_speech_handler(
        self,
        model: str,
        input: str,
        voice: str | None,
        text_to_speech_provider_config: BaseTextToSpeechConfig,
        text_to_speech_optional_params: dict[str, object],
        custom_llm_provider: str,
        litellm_params: dict,
        logging_obj: LiteLLMLoggingObj,
        timeout: float | httpx.Timeout,
        extra_headers: dict[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        stream: bool = False,
    ) -> "HttpxBinaryResponseContent":
        """
        Async version of the text-to-speech handler.
        Uses async HTTP client to make requests.
        """
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),  # pyright: ignore[reportUnknownArgumentType]  # atext_to_speech takes untyped dict
            )
        else:
            async_httpx_client = client

        headers: Final[dict[str, object]] = text_to_speech_provider_config.validate_environment(
            api_key=litellm_params.get("api_key"),
            headers=extra_headers or {},
            model=model,
            api_base=litellm_params.get("api_base"),
        )

        if extra_headers:
            headers.update(text_to_speech_provider_config.transform_caller_headers(extra_headers))

        api_base: Final = text_to_speech_provider_config.get_complete_url(
            model=model,
            api_base=litellm_params.get("api_base"),
            litellm_params=litellm_params,
        )

        request_data: Final = text_to_speech_provider_config.transform_text_to_speech_request(
            model=model,
            input=input,
            voice=voice,
            optional_params=text_to_speech_optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Merge provider-specific headers
        if "headers" in request_data:
            headers.update(request_data["headers"])

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={
                "complete_input_dict": {k: v for k, v in request_data.items() if k != "headers"},
                "api_base": api_base,
                "headers": headers,
            },
        )

        should_stream: Final = stream and text_to_speech_provider_config.supports_streaming

        try:
            # Determine request body type and send appropriately
            if "dict_body" in request_data:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    json=request_data["dict_body"],
                    timeout=timeout,
                    stream=should_stream,
                )
            elif "ssml_body" in request_data:
                response = await async_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=request_data["ssml_body"],
                    timeout=timeout,
                    stream=should_stream,
                )
            else:
                raise ValueError(
                    "No body found in request_data. Must provide one of: dict_body, ssml_body, text_body, binary_body"
                )

        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=text_to_speech_provider_config,
            )

        speech_response: Final = await text_to_speech_provider_config.async_transform_text_to_speech_response(
            model=model,
            raw_response=response,
            logging_obj=logging_obj,
        )
        set_provider_response_headers_in_hidden_params(speech_response, response.headers)
        return speech_response

    #########################################################
    ########## SKILLS API HANDLERS ##########################
    #########################################################

    def _prepare_skill_multipart_request(
        self,
        request_body: dict,
        headers: dict[str, object],
    ) -> tuple[dict[str, object] | None, list | None]:
        """
        Helper to prepare multipart/form-data request for skills API.

        Args:
            request_body: Request body containing files and other fields
            headers: Request headers

        Returns:
            Tuple of (data_dict, files_list) for multipart request, or (None, None) if no files
        """
        if "files" not in request_body or not request_body["files"]:
            return None, None

        # Remove content-type header if present - httpx will set it automatically for multipart
        headers.pop("content-type", None)

        # Prepare files for multipart upload
        files: Final = []
        for file_obj in request_body["files"]:
            files.append(("files[]", file_obj))

        # Prepare data (non-file fields)
        data: Final = {k: v for k, v in request_body.items() if k != "files"}

        return data, files

    def create_skill_handler(
        self,
        url: str,
        request_body: dict[str, object],
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["Skill", Coroutine[object, object, "Skill"]]:
        """Create a skill"""
        if _is_async:
            return self.async_create_skill_handler(
                url=url,
                request_body=request_body,
                skills_api_provider_config=skills_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("display_title", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            # Check if files are present - use multipart/form-data
            data, files = self._prepare_skill_multipart_request(request_body=request_body, headers=headers)

            if files is not None:
                response = sync_httpx_client.post(url=url, headers=headers, data=data, files=files, timeout=timeout)
            else:
                # No files - send as JSON
                response = sync_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        return skills_api_provider_config.transform_create_skill_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_create_skill_handler(
        self,
        url: str,
        request_body: dict[str, object],
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "Skill":
        """Async create a skill"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("display_title", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            # Check if files are present - use multipart/form-data
            data, files = self._prepare_skill_multipart_request(request_body=request_body, headers=headers)

            if files is not None:
                response = await async_httpx_client.post(
                    url=url, headers=headers, data=data, files=files, timeout=timeout
                )
            else:
                # No files - send as JSON
                response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        return skills_api_provider_config.transform_create_skill_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def list_skills_handler(
        self,
        url: str,
        query_params: dict[str, object],
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["ListSkillsResponse", Coroutine[object, object, "ListSkillsResponse"]]:
        """List skills"""
        if _is_async:
            return self.async_list_skills_handler(
                url=url,
                query_params=query_params,
                skills_api_provider_config=skills_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": query_params,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=query_params)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=skills_api_provider_config)
        return skills_api_provider_config.transform_list_skills_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_list_skills_handler(
        self,
        url: str,
        query_params: dict[str, object],
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "ListSkillsResponse":
        """Async list skills"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": query_params,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=query_params)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=skills_api_provider_config)
        return skills_api_provider_config.transform_list_skills_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def get_skill_handler(
        self,
        url: str,
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["Skill", Coroutine[object, object, "Skill"]]:
        """Get a skill"""
        if _is_async:
            return self.async_get_skill_handler(
                url=url,
                skills_api_provider_config=skills_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=skills_api_provider_config)
        return skills_api_provider_config.transform_get_skill_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_get_skill_handler(
        self,
        url: str,
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "Skill":
        """Async get a skill"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=skills_api_provider_config)
        return skills_api_provider_config.transform_get_skill_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def delete_skill_handler(
        self,
        url: str,
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["DeleteSkillResponse", Coroutine[object, object, "DeleteSkillResponse"]]:
        """Delete a skill"""
        if _is_async:
            return self.async_delete_skill_handler(
                url=url,
                skills_api_provider_config=skills_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.delete(url=url, headers=headers, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        return skills_api_provider_config.transform_delete_skill_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_delete_skill_handler(
        self,
        url: str,
        skills_api_provider_config: "BaseSkillsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "DeleteSkillResponse":
        """Async delete a skill"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.delete(url=url, headers=headers, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=skills_api_provider_config,
            )

        return skills_api_provider_config.transform_delete_skill_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    # ===================================
    # Evals API Handlers
    # ===================================

    def create_eval_handler(
        self,
        url: str,
        request_body: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["Eval", Coroutine[object, object, "Eval"]]:
        """Create an eval"""
        if _is_async:
            return self.async_create_eval_handler(
                url=url,
                request_body=request_body,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("display_name", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_create_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_create_eval_handler(
        self,
        url: str,
        request_body: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "Eval":
        """Async create an eval"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("name", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_create_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def list_evals_handler(
        self,
        url: str,
        query_params: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["ListEvalsResponse", Coroutine[object, object, "ListEvalsResponse"]]:
        """List evals"""
        if _is_async:
            return self.async_list_evals_handler(
                url=url,
                query_params=query_params,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": query_params,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=query_params)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_list_evals_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_list_evals_handler(
        self,
        url: str,
        query_params: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "ListEvalsResponse":
        """Async list evals"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "complete_input_dict": query_params,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=query_params)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_list_evals_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def get_eval_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["Eval", Coroutine[object, object, "Eval"]]:
        """Get an eval"""
        if _is_async:
            return self.async_get_eval_handler(
                url=url,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_get_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_get_eval_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "Eval":
        """Async get an eval"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_get_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def update_eval_handler(
        self,
        url: str,
        request_body: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["Eval", Coroutine[object, object, "Eval"]]:
        """Update an eval"""
        if _is_async:
            return self.async_update_eval_handler(
                url=url,
                request_body=request_body,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("display_name", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_update_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_update_eval_handler(
        self,
        url: str,
        request_body: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "Eval":
        """Async update an eval"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("display_name", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_update_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def delete_eval_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["DeleteEvalResponse", Coroutine[object, object, "DeleteEvalResponse"]]:
        """Delete an eval"""
        if _is_async:
            return self.async_delete_eval_handler(
                url=url,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.delete(url=url, headers=headers, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_delete_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_delete_eval_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "DeleteEvalResponse":
        """Async delete an eval"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.delete(url=url, headers=headers, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_delete_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def cancel_eval_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["CancelEvalResponse", Coroutine[object, object, "CancelEvalResponse"]]:
        """Cancel an eval"""
        if _is_async:
            return self.async_cancel_eval_handler(
                url=url,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json={}, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_cancel_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_cancel_eval_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "CancelEvalResponse":
        """Async cancel an eval"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.post(url=url, headers=headers, json={}, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_cancel_eval_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    # ===================================
    # Eval Runs API Handlers
    # ===================================

    def create_run_handler(
        self,
        url: str,
        request_body: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["Run", Coroutine[object, object, "Run"]]:
        """Create a run"""
        if _is_async:
            return self.async_create_run_handler(
                url=url,
                request_body=request_body,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("name", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_create_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_create_run_handler(
        self,
        url: str,
        request_body: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "Run":
        """Async create a run"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input=request_body.get("name", ""),
            api_key="",
            additional_args={
                "complete_input_dict": request_body,
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response = await async_httpx_client.post(url=url, headers=headers, json=request_body, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_create_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def list_runs_handler(
        self,
        url: str,
        query_params: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["ListRunsResponse", Coroutine[object, object, "ListRunsResponse"]]:
        """List runs"""
        if _is_async:
            return self.async_list_runs_handler(
                url=url,
                query_params=query_params,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": query_params,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers, params=query_params)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_list_runs_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_list_runs_handler(
        self,
        url: str,
        query_params: dict[str, object],
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "ListRunsResponse":
        """Async list runs"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
                "params": query_params,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers, params=query_params)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_list_runs_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def get_run_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["Run", Coroutine[object, object, "Run"]]:
        """Get a run"""
        if _is_async:
            return self.async_get_run_handler(
                url=url,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_get_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_get_run_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "Run":
        """Async get a run"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.get(url=url, headers=headers)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        self._raise_for_provider_error_status(response=response, provider_config=evals_api_provider_config)
        return evals_api_provider_config.transform_get_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def cancel_run_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["CancelRunResponse", Coroutine[object, object, "CancelRunResponse"]]:
        """Cancel a run"""
        if _is_async:
            return self.async_cancel_run_handler(
                url=url,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.post(url=url, headers=headers, json={}, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_cancel_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_cancel_run_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "CancelRunResponse":
        """Async cancel a run"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.post(url=url, headers=headers, json={}, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_cancel_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    def delete_run_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        _is_async: bool = False,
        shared_session: Optional["ClientSession"] = None,
    ) -> Union["RunDeleteResponse", Coroutine[object, object, "RunDeleteResponse"]]:
        """Delete a run"""
        if _is_async:
            return self.async_delete_run_handler(
                url=url,
                evals_api_provider_config=evals_api_provider_config,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=logging_obj,
                extra_headers=extra_headers,
                timeout=timeout,
                client=client,
                shared_session=shared_session,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client(params={"ssl_verify": litellm_params.get("ssl_verify", None)})
        else:
            sync_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = sync_httpx_client.delete(url=url, headers=headers, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_delete_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )

    async def async_delete_run_handler(
        self,
        url: str,
        evals_api_provider_config: "BaseEvalsAPIConfig",
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        extra_headers: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> "RunDeleteResponse":
        """Async delete a run"""
        if client is None or not isinstance(client, AsyncHTTPHandler):
            async_httpx_client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders(custom_llm_provider),
                params=_build_async_client_params(litellm_params),
            )
        else:
            async_httpx_client = client

        headers: Final = extra_headers or {}

        logging_obj.pre_call(
            input="",
            api_key="",
            additional_args={
                "api_base": url,
                "headers": headers,
            },
        )

        try:
            response: Final = await async_httpx_client.delete(url=url, headers=headers, timeout=timeout)
        except Exception as e:
            raise self._handle_error(
                e=e,
                provider_config=evals_api_provider_config,
            )

        return evals_api_provider_config.transform_delete_run_response(
            raw_response=response,
            logging_obj=logging_obj,
        )
