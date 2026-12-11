import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import redact_string, verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.utils import StandardLoggingRecoveredProviderError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


class _RecoveredProviderErrorDetail(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    type: str | None = None
    message: str | None = None


class _RecoveredProviderErrorPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    error: _RecoveredProviderErrorDetail | None = None
    type: str | None = None
    message: str | None = None


def parse_recovered_provider_error_payload(raw_text: str) -> _RecoveredProviderErrorPayload:
    try:
        return _RecoveredProviderErrorPayload.model_validate_json(raw_text)
    except ValidationError:
        return _RecoveredProviderErrorPayload()


def build_recovered_provider_error(
    *,
    attempt: int,
    status_code: int,
    raw_text: str,
    trigger: str,
    error_type: str | None = None,
    error_message: str | None = None,
) -> StandardLoggingRecoveredProviderError:
    payload: Final = parse_recovered_provider_error_payload(raw_text)
    nested: Final = payload.error
    parsed_type: Final[str | None] = (
        (nested.type or None)
        if nested is not None
        else (payload.type if payload.type and payload.type != "error" else None)
    )
    parsed_message: Final[str] = (nested.message or raw_text) if nested is not None else (payload.message or raw_text)
    resolved_type: Final[str | None] = error_type if error_type is not None else parsed_type
    resolved_message: Final[str] = error_message if error_message is not None else parsed_message
    return StandardLoggingRecoveredProviderError(
        attempt=attempt,
        status_code=status_code,
        trigger=trigger,
        error_type=resolved_type,
        error_message=redact_string(resolved_message)[:1000],
    )


def _extract_error_fields_from_body(body: object) -> tuple[str | None, str | None]:
    mapping: Final = as_str_mapping(body)
    if mapping is None:
        return None, None
    nested: Final = as_str_mapping(mapping.get("error"))
    source: Final = nested if nested is not None else mapping
    raw_type: Final[object] = source.get("type")
    raw_message: Final[object] = source.get("message")
    error_type: Final[str | None] = (
        raw_type if isinstance(raw_type, str) and raw_type and (nested is not None or raw_type != "error") else None
    )
    error_message: Final[str | None] = raw_message if isinstance(raw_message, str) and raw_message else None
    return error_type, error_message


def extract_status_code_from_exception(error: Exception) -> int:
    if isinstance(error, httpx.HTTPStatusError):
        raw_status: Final[object] = getattr(error.response, "status_code", 0)
        return raw_status if isinstance(raw_status, int) else 0
    direct_status: Final[object] = getattr(error, "status_code", None)
    if isinstance(direct_status, int):
        return direct_status
    response: Final[object] = getattr(error, "response", None)
    response_status: Final[object] = getattr(response, "status_code", None)
    return response_status if isinstance(response_status, int) else 0


def build_recovered_provider_error_from_exception(
    *,
    error: Exception,
    attempt: int,
    trigger: str,
) -> StandardLoggingRecoveredProviderError:
    status_code: Final[int] = extract_status_code_from_exception(error)
    if isinstance(error, httpx.HTTPStatusError):
        raw_text_attr: Final[object] = getattr(error.response, "text", None)
        raw_text: Final[str] = raw_text_attr if isinstance(raw_text_attr, str) else str(error)
        return build_recovered_provider_error(
            attempt=attempt,
            status_code=status_code,
            raw_text=raw_text,
            trigger=trigger,
        )

    body_type, body_message = _extract_error_fields_from_body(getattr(error, "body", None))
    response: Final[object] = getattr(error, "response", None)
    response_text: Final[object] = getattr(response, "text", None)
    message_attr: Final[object] = getattr(error, "message", None)
    raw_text_fallback: Final[str] = (
        response_text
        if isinstance(response_text, str) and response_text
        else (message_attr if isinstance(message_attr, str) and message_attr else str(error))
    )
    return build_recovered_provider_error(
        attempt=attempt,
        status_code=status_code,
        raw_text=raw_text_fallback,
        trigger=trigger,
        error_type=body_type,
        error_message=body_message,
    )


def snapshot_original_request_before_retry(
    logging_obj: "LiteLLMLoggingObj",
    request_body: Mapping[str, object],
    *,
    messages: object = None,
) -> None:
    details: Final = logging_obj.model_call_details
    request_messages: Final[object] = request_body.get("messages")
    target_messages: Final[object] = messages if messages is not None else request_messages

    if target_messages is not None:
        if details.get("messages") is target_messages:
            details.update({"messages": copy.deepcopy(target_messages)})
        if details.get("input") is target_messages:
            details.update({"input": copy.deepcopy(target_messages)})

    additional_args: Final[object] = details.get("additional_args")
    if (
        isinstance(additional_args, dict)
        and "complete_input_dict" in additional_args
        and additional_args["complete_input_dict"] is request_body
    ):
        additional_args["complete_input_dict"] = copy.deepcopy(request_body)


def log_recovered_provider_error_retry(
    *,
    handler_name: str,
    status_code: int,
    trigger: str,
    model: str | None,
    next_attempt: int,
    max_attempts: int,
) -> None:
    verbose_logger.warning(
        "%s: retrying after a recoverable HTTP error (status=%s, trigger=%s, model=%s, attempt=%s/%s).",
        handler_name,
        status_code,
        trigger,
        model,
        next_attempt,
        max_attempts,
    )
