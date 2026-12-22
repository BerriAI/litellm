from collections.abc import Callable, Coroutine, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Final, TypeAlias

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from litellm._logging import redact_string
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.llms.anthropic.common_utils import is_claude_strict_tools_rejection
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.common_utils import (
    NativeOutputFallback,
    bedrock_strict_tools_fallback,
    is_bedrock_native_output_rejection,
    is_bedrock_stream_permission_denial,
    warn_bedrock_native_output_rejected,
    warn_bedrock_native_output_stream_denied,
    warn_bedrock_strict_tools_dropped,
)
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.utils import ModelResponse, StandardLoggingRecoveredProviderError
from litellm.utils import CustomStreamWrapper

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

NativeOutputResponse: TypeAlias = ModelResponse | CustomStreamWrapper
NativeOutputAttemptResult: TypeAlias = NativeOutputResponse | Coroutine[object, object, NativeOutputResponse]
NativeOutputAttempt: TypeAlias = Callable[[NativeOutputFallback | None], NativeOutputAttemptResult]
NativeOutputFallbackFactory: TypeAlias = Callable[[], NativeOutputFallback | None]

_TRIGGER_NATIVE_OUTPUT_FALLBACK: Final = "native_output_fallback"
_TRIGGER_BUFFERED_STREAM_FALLBACK: Final = "buffered_stream_fallback"
_TRIGGER_STRICT_TOOLS_DROP: Final = "strict_tools_drop"


class _BedrockRecoveredErrorDetail(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    type: str | None = None
    message: str | None = None


class _BedrockRecoveredErrorPayload(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)
    error: _BedrockRecoveredErrorDetail | None = None
    aws_type: str | None = Field(default=None, alias="__type")
    type: str | None = None
    message: str | None = None
    aws_message: str | None = Field(default=None, alias="Message")


def _parse_recovered_provider_error_payload(raw_text: str) -> _BedrockRecoveredErrorPayload:
    try:
        return _BedrockRecoveredErrorPayload.model_validate_json(raw_text)
    except ValidationError:
        return _BedrockRecoveredErrorPayload()


_HEADERS_MAPPING: Final = TypeAdapter(Mapping[str, object])


def _header_error_type(error: BaseLLMException) -> str | None:
    raw_headers: Final = attribute_or_none(error, "headers")
    if not isinstance(raw_headers, Mapping):
        return None
    try:
        headers: Final = _HEADERS_MAPPING.validate_python(raw_headers)
    except ValidationError:
        return None
    for key, value in headers.items():
        if key.lower() == "x-amzn-errortype" and isinstance(value, str):
            return value.split(":", 1)[0].strip() or None
    return None


def _build_recovered_provider_error(
    *,
    attempt: int,
    error: BaseLLMException,
    trigger: str,
) -> StandardLoggingRecoveredProviderError:
    raw_text: Final = error.message
    payload: Final = _parse_recovered_provider_error_payload(raw_text)
    nested: Final = payload.error
    body_error_type: Final[str | None] = (
        (nested.type or None)
        if nested is not None
        else (payload.aws_type or (payload.type if payload.type and payload.type != "error" else None))
    )
    error_type: Final[str | None] = body_error_type or _header_error_type(error)
    error_message: Final[str] = (
        (nested.message or raw_text) if nested is not None else (payload.message or payload.aws_message or raw_text)
    )
    return StandardLoggingRecoveredProviderError(
        attempt=attempt,
        status_code=error.status_code,
        trigger=trigger,
        error_type=error_type,
        error_message=redact_string(error_message)[:1000],
    )


@dataclass(frozen=True, slots=True)
class _SelectedFallback:
    fallback: NativeOutputFallback
    native_output_retry: bool
    recovered_error: StandardLoggingRecoveredProviderError
    buffered_native_output: bool = False


_RetryFor: TypeAlias = Callable[[BaseLLMException], _SelectedFallback | None]
_NextRetryFor: TypeAlias = Callable[[BaseLLMException, _SelectedFallback, int], _SelectedFallback | None]


def _native_output_rejection_retry(
    error: BaseLLMException, fallback: NativeOutputFallbackFactory, model: str, failed_attempt: int
) -> NativeOutputFallback | None:
    retry: Final = fallback()
    if retry is not None:
        warn_bedrock_native_output_rejected(
            model,
            error.message,
            status_code=error.status_code,
            trigger=_TRIGGER_NATIVE_OUTPUT_FALLBACK,
            attempt=failed_attempt + 1,
        )
    return retry


def _buffered(retry: NativeOutputFallback) -> NativeOutputFallback:
    return NativeOutputFallback(
        optional_params={**retry.optional_params, "fake_stream": True}, litellm_params=retry.litellm_params
    )


def _buffered_stream_retry(
    error: BaseLLMException, fallback: NativeOutputFallbackFactory, model: str, failed_attempt: int
) -> NativeOutputFallback | None:
    retry: Final = fallback()
    if retry is None or retry.optional_params.get("fake_stream") is not True:
        return None
    warn_bedrock_native_output_stream_denied(
        model,
        status_code=error.status_code,
        trigger=_TRIGGER_BUFFERED_STREAM_FALLBACK,
        attempt=failed_attempt + 1,
    )
    return retry


def _native_output_retry(
    error: BaseLLMException,
    fallback: NativeOutputFallbackFactory | None,
    buffered_stream_fallback: NativeOutputFallbackFactory | None,
    model: str,
    failed_attempt: int,
) -> _SelectedFallback | None:
    if fallback is not None and is_bedrock_native_output_rejection(error.status_code, error.message):
        rejection_retry: Final = _native_output_rejection_retry(error, fallback, model, failed_attempt)
        return (
            None
            if rejection_retry is None
            else _SelectedFallback(
                rejection_retry,
                native_output_retry=True,
                recovered_error=_build_recovered_provider_error(
                    attempt=failed_attempt,
                    error=error,
                    trigger=_TRIGGER_NATIVE_OUTPUT_FALLBACK,
                ),
            )
        )
    if buffered_stream_fallback is not None and is_bedrock_stream_permission_denial(error.status_code, error.message):
        stream_retry: Final = _buffered_stream_retry(error, buffered_stream_fallback, model, failed_attempt)
        return (
            None
            if stream_retry is None
            else _SelectedFallback(
                stream_retry,
                native_output_retry=True,
                recovered_error=_build_recovered_provider_error(
                    attempt=failed_attempt,
                    error=error,
                    trigger=_TRIGGER_BUFFERED_STREAM_FALLBACK,
                ),
                buffered_native_output=True,
            )
        )
    return None


def _strict_tools_retry(
    error: BaseLLMException, fallback: NativeOutputFallbackFactory | None, model: str, failed_attempt: int
) -> NativeOutputFallback | None:
    if fallback is None or not is_claude_strict_tools_rejection(error.status_code, error.message):
        return None
    retry: Final = fallback()
    if retry is not None:
        warn_bedrock_strict_tools_dropped(
            model,
            status_code=error.status_code,
            trigger=_TRIGGER_STRICT_TOOLS_DROP,
            attempt=failed_attempt + 1,
        )
    return retry


def _fallback_for(
    error: BaseLLMException,
    fallback: NativeOutputFallbackFactory | None,
    buffered_stream_fallback: NativeOutputFallbackFactory | None,
    strict_tools_fallback: NativeOutputFallbackFactory | None,
    model: str,
) -> _SelectedFallback | None:
    native_output_retry: Final = _native_output_retry(
        error, fallback, buffered_stream_fallback, model, failed_attempt=1
    )
    if native_output_retry is not None:
        return native_output_retry
    strict_tools_retry: Final = _strict_tools_retry(error, strict_tools_fallback, model, failed_attempt=1)
    if strict_tools_retry is None:
        return None
    return _SelectedFallback(
        strict_tools_retry,
        native_output_retry=False,
        recovered_error=_build_recovered_provider_error(
            attempt=1,
            error=error,
            trigger=_TRIGGER_STRICT_TOOLS_DROP,
        ),
    )


def _strict_tools_retry_after_native_output_retry(
    error: BaseLLMException,
    retry: _SelectedFallback,
    strict_tools_fallback: NativeOutputFallbackFactory | None,
    model: str,
    failed_attempt: int,
) -> NativeOutputFallback | None:
    if (
        not retry.native_output_retry
        or strict_tools_fallback is None
        or not is_claude_strict_tools_rejection(error.status_code, error.message)
    ):
        return None
    composed_retry: Final = bedrock_strict_tools_fallback(
        model, retry.fallback.optional_params, retry.fallback.litellm_params
    )
    if composed_retry is not None:
        warn_bedrock_strict_tools_dropped(
            model,
            status_code=error.status_code,
            trigger=_TRIGGER_STRICT_TOOLS_DROP,
            attempt=failed_attempt + 1,
        )
    return composed_retry


def _next_retry(
    error: BaseLLMException,
    retry: _SelectedFallback,
    failed_attempt: int,
    fallback: NativeOutputFallbackFactory | None,
    strict_tools_fallback: NativeOutputFallbackFactory | None,
    model: str,
) -> _SelectedFallback | None:
    if (
        retry.buffered_native_output
        and fallback is not None
        and is_bedrock_native_output_rejection(error.status_code, error.message)
    ):
        rejection_retry: Final = _native_output_rejection_retry(error, fallback, model, failed_attempt)
        return (
            None
            if rejection_retry is None
            else _SelectedFallback(
                _buffered(rejection_retry),
                native_output_retry=True,
                recovered_error=_build_recovered_provider_error(
                    attempt=failed_attempt,
                    error=error,
                    trigger=_TRIGGER_NATIVE_OUTPUT_FALLBACK,
                ),
            )
        )
    composed_retry: Final = _strict_tools_retry_after_native_output_retry(
        error, retry, strict_tools_fallback, model, failed_attempt
    )
    return (
        None
        if composed_retry is None
        else _SelectedFallback(
            composed_retry,
            native_output_retry=False,
            recovered_error=_build_recovered_provider_error(
                attempt=failed_attempt,
                error=error,
                trigger=_TRIGGER_STRICT_TOOLS_DROP,
            ),
        )
    )


def _retry_logging_context(logging_obj: "LiteLLMLoggingObj | None") -> AbstractContextManager[None]:
    return nullcontext() if logging_obj is None else logging_obj.preserving_original_request_for_retry()


def _record_recovered(
    logging_obj: "LiteLLMLoggingObj | None",
    recovered_errors: tuple[StandardLoggingRecoveredProviderError, ...],
) -> None:
    if logging_obj is not None:
        logging_obj.record_recovered_provider_errors(recovered_errors)


def _attempt_or_next_retry(
    attempt: NativeOutputAttempt,
    retry: _SelectedFallback,
    next_retry_for: _NextRetryFor,
    failed_attempt: int,
    recovered_errors: tuple[StandardLoggingRecoveredProviderError, ...],
    logging_obj: "LiteLLMLoggingObj | None",
) -> NativeOutputAttemptResult | _SelectedFallback:
    try:
        with _retry_logging_context(logging_obj):
            response: Final = attempt(retry.fallback)
    except BaseLLMException as error:
        next_retry: Final = next_retry_for(error, retry, failed_attempt)
        if next_retry is None:
            raise
        return next_retry
    _record_recovered(logging_obj, recovered_errors)
    return response


def _attempt_retries(
    attempt: NativeOutputAttempt,
    retry: _SelectedFallback,
    next_retry_for: _NextRetryFor,
    logging_obj: "LiteLLMLoggingObj | None",
) -> NativeOutputAttemptResult:
    first_recovered: Final = (retry.recovered_error,)
    after_first_retry: Final = _attempt_or_next_retry(attempt, retry, next_retry_for, 2, first_recovered, logging_obj)
    if not isinstance(after_first_retry, _SelectedFallback):
        return after_first_retry
    second_recovered: Final = (*first_recovered, after_first_retry.recovered_error)
    after_second_retry: Final = _attempt_or_next_retry(
        attempt, after_first_retry, next_retry_for, 3, second_recovered, logging_obj
    )
    if not isinstance(after_second_retry, _SelectedFallback):
        return after_second_retry
    with _retry_logging_context(logging_obj):
        response: Final = attempt(after_second_retry.fallback)
    _record_recovered(logging_obj, (*second_recovered, after_second_retry.recovered_error))
    return response


async def _await_or_next_retry(
    attempt: NativeOutputAttempt,
    retry: _SelectedFallback,
    next_retry_for: _NextRetryFor,
    failed_attempt: int,
    recovered_errors: tuple[StandardLoggingRecoveredProviderError, ...],
    logging_obj: "LiteLLMLoggingObj | None",
) -> NativeOutputResponse | _SelectedFallback:
    try:
        with _retry_logging_context(logging_obj):
            result: Final = attempt(retry.fallback)
            response: Final = await result if isinstance(result, Coroutine) else result
    except BaseLLMException as error:
        next_retry: Final = next_retry_for(error, retry, failed_attempt)
        if next_retry is None:
            raise
        return next_retry
    _record_recovered(logging_obj, recovered_errors)
    return response


async def _await_retries(
    attempt: NativeOutputAttempt,
    retry: _SelectedFallback,
    next_retry_for: _NextRetryFor,
    logging_obj: "LiteLLMLoggingObj | None",
) -> NativeOutputResponse:
    first_recovered: Final = (retry.recovered_error,)
    after_first_retry: Final = await _await_or_next_retry(
        attempt, retry, next_retry_for, 2, first_recovered, logging_obj
    )
    if not isinstance(after_first_retry, _SelectedFallback):
        return after_first_retry
    second_recovered: Final = (*first_recovered, after_first_retry.recovered_error)
    after_second_retry: Final = await _await_or_next_retry(
        attempt, after_first_retry, next_retry_for, 3, second_recovered, logging_obj
    )
    if not isinstance(after_second_retry, _SelectedFallback):
        return after_second_retry
    with _retry_logging_context(logging_obj):
        last_attempt: Final = attempt(after_second_retry.fallback)
        response: Final = await last_attempt if isinstance(last_attempt, Coroutine) else last_attempt
    _record_recovered(logging_obj, (*second_recovered, after_second_retry.recovered_error))
    return response


async def _await_with_native_output_fallback(
    first_attempt: Coroutine[object, object, NativeOutputResponse],
    attempt: NativeOutputAttempt,
    retry_for: _RetryFor,
    next_retry_for: _NextRetryFor,
    logging_obj: "LiteLLMLoggingObj | None",
) -> NativeOutputResponse:
    try:
        return await first_attempt
    except BaseLLMException as error:
        retry: Final = retry_for(error)
        if retry is None:
            raise
    return await _await_retries(attempt, retry, next_retry_for, logging_obj)


def call_with_native_output_fallback(
    attempt: NativeOutputAttempt,
    fallback: NativeOutputFallbackFactory | None,
    model: str,
    strict_tools_fallback: NativeOutputFallbackFactory | None = None,
    buffered_stream_fallback: NativeOutputFallbackFactory | None = None,
    logging_obj: "LiteLLMLoggingObj | None" = None,
) -> NativeOutputAttemptResult:
    if fallback is None and strict_tools_fallback is None and buffered_stream_fallback is None:
        return attempt(None)
    retry_for: Final = partial(
        _fallback_for,
        fallback=fallback,
        buffered_stream_fallback=buffered_stream_fallback,
        strict_tools_fallback=strict_tools_fallback,
        model=model,
    )
    next_retry_for: Final = partial(
        _next_retry, fallback=fallback, strict_tools_fallback=strict_tools_fallback, model=model
    )
    try:
        first_attempt: Final = attempt(None)
    except BaseLLMException as error:
        retry: Final = retry_for(error)
        if retry is None:
            raise
        return _attempt_retries(attempt, retry, next_retry_for, logging_obj)
    if isinstance(first_attempt, Coroutine):
        return _await_with_native_output_fallback(first_attempt, attempt, retry_for, next_retry_for, logging_obj)
    return first_attempt
