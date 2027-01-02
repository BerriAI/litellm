from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Final, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm import verbose_logger
from litellm.litellm_core_utils.core_helpers import independent_snapshot
from litellm.litellm_core_utils.secret_redaction import redact_string
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.vertex_ai import RequestBody
from litellm.types.utils import StandardLoggingRecoveredProviderError
from litellm.utils import is_cached_message

from .known_cached_contents import names_rejected_cache

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

Built = TypeVar("Built")
Sent = TypeVar("Sent")


class _RecoveredErrorDetail(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    status: str | None = None
    type: str | None = None
    message: str | None = None


class _RecoveredErrorPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    error: _RecoveredErrorDetail | None = None
    status: str | None = None
    type: str | None = None
    message: str | None = None


_RECOVERED_ERROR_PAYLOAD_LIST: Final = TypeAdapter(list[_RecoveredErrorPayload])


def _parse_recovered_error_payload(raw_text: str) -> _RecoveredErrorPayload:
    try:
        return _RecoveredErrorPayload.model_validate_json(raw_text)
    except ValidationError:
        try:
            items: Final = _RECOVERED_ERROR_PAYLOAD_LIST.validate_json(raw_text)
            if items:
                return items[0]
        except ValidationError:
            pass
    return _RecoveredErrorPayload()


def record_recovered_provider_error(
    *,
    error: httpx.HTTPStatusError | BaseLLMException,
    trigger: str,
    retried_request_body: Mapping[str, object],
    logging_obj: "LiteLLMLoggingObj | None" = None,
    model: str | None = None,
) -> StandardLoggingRecoveredProviderError:
    status_code, raw_text = status_and_message(error)
    existing: Final = tuple(logging_obj.recovered_provider_errors or ()) if logging_obj is not None else ()
    failed_attempt: Final = len(existing) + 1
    logged_model: Final = logging_obj.model if logging_obj is not None else None
    resolved_model: Final = model or logged_model or "unknown"
    verbose_logger.warning(
        "Vertex/Gemini: retrying after a recoverable HTTP error (status=%s, trigger=%s, model=%s, attempt=%s).",
        status_code,
        trigger,
        resolved_model,
        failed_attempt + 1,
    )
    payload: Final = _parse_recovered_error_payload(raw_text)
    nested: Final = payload.error
    error_type: Final[str | None] = (
        (nested.status or nested.type or None)
        if nested is not None
        else (payload.status or (payload.type if payload.type and payload.type != "error" else None))
    )
    error_message: Final[str] = (nested.message or raw_text) if nested is not None else (payload.message or raw_text)
    entry: Final = StandardLoggingRecoveredProviderError(
        attempt=failed_attempt,
        status_code=status_code,
        trigger=trigger,
        error_type=error_type,
        error_message=redact_string(error_message)[:1000],
    )
    if logging_obj is not None:
        logging_obj.record_recovered_provider_errors(
            (*existing, entry),
            retried_request_body=retried_request_body,
        )
    return entry


def _build_from_copies(
    build: Callable[..., Built], messages: Sequence[AllMessageValues], optional_params: Mapping[str, object]
) -> Built:
    return build(messages=deepcopy(list(messages)), optional_params=independent_snapshot(dict(optional_params)))


def cache_rebuilds(
    build: Callable[..., Built], messages: list[AllMessageValues], optional_params: dict[str, object]
) -> tuple[Callable[[], Built], Callable[[], Built]] | tuple[None, None]:
    """Returns one build with a fresh cache and one with the history inline, both over a snapshot of the inputs
    taken before the first transform, which pops keys from ``optional_params`` and ``messages``. Each call
    copies the snapshot again, since every transform consumes the inputs it is given."""
    if not any(map(is_cached_message, messages)):
        return None, None
    from_snapshot: Final = partial(
        _build_from_copies, messages=deepcopy(messages), optional_params=independent_snapshot(optional_params)
    )
    return partial(from_snapshot, build), partial(from_snapshot, partial(build, context_caching=False))


def status_and_message(error: httpx.HTTPStatusError | BaseLLMException) -> tuple[int, str]:
    match error:
        case httpx.HTTPStatusError():
            return error.response.status_code, error.response.text
        case BaseLLMException():
            return error.status_code, error.message


def _cache_rejected(body: RequestBody, error: httpx.HTTPStatusError | BaseLLMException) -> bool:
    return body.get("cachedContent") is not None and names_rejected_cache(*status_and_message(error))


_PRE_CALL_DETAIL_KEYS: Final = (
    "input",
    "api_key",
    "additional_args",
    "log_event_type",
    "model",
    "raw_request_typed_dict",
    "api_call_start_time",
    "current_attempt_api_call_start_time",
)
_MISSING: Final = object()


class _PreCallSnapshot:
    def __init__(self, logging_obj: "LiteLLMLoggingObj | None") -> None:
        self._logging_obj: Final = logging_obj
        self._saved_classifier_input = logging_obj.classifier_input if logging_obj is not None else None
        self._saved_model_info_api_key = logging_obj.model_info_api_key if logging_obj is not None else None
        self._saved_model_info_api_base = logging_obj.model_info_api_base if logging_obj is not None else None
        if logging_obj is None:
            self._saved_details: tuple[tuple[str, object], ...] = ()
            self._saved_api_base: object = _MISSING
            self._saved_raw_request: object = _MISSING
            return
        details: Final = logging_obj.model_call_details
        self._saved_details = tuple((key, details.get(key, _MISSING)) for key in _PRE_CALL_DETAIL_KEYS)
        litellm_params: Final = details.get("litellm_params")
        self._saved_api_base = litellm_params.get("api_base", _MISSING) if litellm_params is not None else _MISSING
        metadata: Final = litellm_params.get("metadata") if litellm_params is not None else None
        self._saved_raw_request = metadata.get("raw_request", _MISSING) if metadata is not None else _MISSING

    def restore(self) -> None:
        if self._logging_obj is None:
            return
        details: Final = self._logging_obj.model_call_details
        for key, value in self._saved_details:
            if value is _MISSING:
                details.pop(key, None)
            else:
                details[key] = value
        litellm_params: Final = details.get("litellm_params")
        if litellm_params is not None:
            if self._saved_api_base is _MISSING:
                litellm_params.pop("api_base", None)
            else:
                litellm_params["api_base"] = self._saved_api_base
            metadata: Final = litellm_params.get("metadata")
            if metadata is not None:
                if self._saved_raw_request is _MISSING:
                    metadata.pop("raw_request", None)
                else:
                    metadata["raw_request"] = self._saved_raw_request
        self._logging_obj.classifier_input = self._saved_classifier_input
        self._logging_obj.model_info_api_key = self._saved_model_info_api_key
        self._logging_obj.model_info_api_base = self._saved_model_info_api_base


async def post_with_fresh_cache_async(
    body: RequestBody,
    rebuild: Callable[[], Awaitable[RequestBody]] | None,
    post: Callable[[RequestBody], Awaitable[Sent]],
    logging_obj: "LiteLLMLoggingObj | None" = None,
    model: str | None = None,
) -> tuple[RequestBody, Sent]:
    try:
        return body, await post(body)
    except (httpx.HTTPStatusError, BaseLLMException) as error:
        if rebuild is None or not _cache_rejected(body, error):
            raise
        snapshot: Final = _PreCallSnapshot(logging_obj)
        try:
            fresh_body: Final = await rebuild()
        finally:
            snapshot.restore()
        if fresh_body.get("cachedContent") == body.get("cachedContent"):
            raise
        record_recovered_provider_error(
            error=error,
            trigger="rejected_cache_rebuild",
            retried_request_body=fresh_body,
            logging_obj=logging_obj,
            model=model,
        )
    return fresh_body, await post(fresh_body)


def post_with_fresh_cache_sync(
    body: RequestBody,
    rebuild: Callable[[], RequestBody] | None,
    post: Callable[[RequestBody], Sent],
    logging_obj: "LiteLLMLoggingObj | None" = None,
    model: str | None = None,
) -> tuple[RequestBody, Sent]:
    try:
        return body, post(body)
    except (httpx.HTTPStatusError, BaseLLMException) as error:
        if rebuild is None or not _cache_rejected(body, error):
            raise
        snapshot: Final = _PreCallSnapshot(logging_obj)
        try:
            fresh_body: Final = rebuild()
        finally:
            snapshot.restore()
        if fresh_body.get("cachedContent") == body.get("cachedContent"):
            raise
        record_recovered_provider_error(
            error=error,
            trigger="rejected_cache_rebuild",
            retried_request_body=fresh_body,
            logging_obj=logging_obj,
            model=model,
        )
    return fresh_body, post(fresh_body)
