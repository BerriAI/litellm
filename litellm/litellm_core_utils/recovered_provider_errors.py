import copy
import pickle
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import redact_string, verbose_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.logging_utils import logged_provider_request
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
    direct_status: Final = attribute_or_none(error, "status_code")
    if isinstance(direct_status, int):
        return direct_status
    response: Final = attribute_or_none(error, "response")
    response_status: Final = attribute_or_none(response, "status_code")
    return response_status if isinstance(response_status, int) else 0


def build_recovered_provider_error_from_exception(
    *,
    error: Exception,
    attempt: int,
    trigger: str,
) -> StandardLoggingRecoveredProviderError:
    status_code: Final[int] = extract_status_code_from_exception(error)
    if isinstance(error, httpx.HTTPStatusError):
        raw_text_attr: Final = attribute_or_none(error.response, "text")
        raw_text: Final[str] = raw_text_attr if isinstance(raw_text_attr, str) else str(error)
        return build_recovered_provider_error(
            attempt=attempt,
            status_code=status_code,
            raw_text=raw_text,
            trigger=trigger,
        )

    body_type, body_message = _extract_error_fields_from_body(attribute_or_none(error, "body"))
    response: Final = attribute_or_none(error, "response")
    response_text: Final = attribute_or_none(response, "text")
    message_attr: Final = attribute_or_none(error, "message")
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


_T = TypeVar("_T")


def _try_deepcopy(value: _T) -> _T | None:
    try:
        return copy.deepcopy(value)
    except (TypeError, copy.Error, pickle.PickleError, AttributeError, RecursionError, NotImplementedError) as exc:
        verbose_logger.debug("Skipping deep copy before retry for uncopyable request value: %s", exc)
        return None


def _deepcopy_or_keep(value: _T) -> _T:
    copied: Final = _try_deepcopy(value)
    return copied if copied is not None else value


def _clone_value_or_enqueue(
    value: object,
    memo: dict[int, object],  # mutable-ok: iterative cycle-safe clone memo
    dict_stack: list[tuple[Mapping[str, object], dict[str, object]]],  # mutable-ok: iterative clone stack
    list_stack: list[tuple[Sequence[object], list[object]]],  # mutable-ok: iterative clone stack
) -> object:
    copied: Final = _try_deepcopy(value)
    if copied is not None:
        return copied
    val_id: Final = id(value)
    if val_id in memo:
        return memo[val_id]
    val_mapping: Final = as_str_mapping(value)
    if val_mapping is not None:
        child_dict: Final[dict[str, object]] = {}  # mutable-ok: cloned child dict
        memo[val_id] = child_dict
        dict_stack.append((val_mapping, child_dict))
        return child_dict
    val_list: Final = as_object_list(value)
    if val_list is not None:
        child_list: Final[list[object]] = []  # mutable-ok: cloned child list
        memo[val_id] = child_list
        list_stack.append((val_list, child_list))
        return child_list
    return value


def _deepcopy_best_effort(root: object) -> object:
    copied: Final = _try_deepcopy(root)
    if copied is not None:
        return copied
    memo: Final[dict[int, object]] = {}  # mutable-ok: iterative cycle-safe clone memo
    dict_stack: Final[list[tuple[Mapping[str, object], dict[str, object]]]] = []  # mutable-ok: iterative clone stack
    list_stack: Final[list[tuple[Sequence[object], list[object]]]] = []  # mutable-ok: iterative clone stack
    result: Final = _clone_value_or_enqueue(root, memo, dict_stack, list_stack)
    while dict_stack or list_stack:
        if dict_stack:
            src_mapping, dst_dict = dict_stack.pop()
            for key, val in src_mapping.items():
                dst_dict[key] = _clone_value_or_enqueue(val, memo, dict_stack, list_stack)
        if list_stack:
            src_list, dst_list = list_stack.pop()
            for item in src_list:
                dst_list.append(_clone_value_or_enqueue(item, memo, dict_stack, list_stack))
    return result


def record_recovered_provider_errors_safely(
    logging_obj: "LiteLLMLoggingObj",
    errors: Sequence[StandardLoggingRecoveredProviderError],
    retried_request_body: Mapping[str, object] | None = None,
) -> None:
    try:
        logging_obj.record_recovered_provider_errors(errors, retried_request_body=retried_request_body)
    except (
        TypeError,
        copy.Error,
        pickle.PickleError,
        AttributeError,
        RecursionError,
        NotImplementedError,
    ) as exc:
        verbose_logger.debug(
            "Skipping deep copy of retried_request_body for uncopyable request value: %s",
            exc,
        )
        logging_obj.record_recovered_provider_errors(errors, retried_request_body=None)
        if retried_request_body is not None:
            copied_body: Final = _deepcopy_best_effort(dict(logged_provider_request(retried_request_body)))
            logging_obj.model_call_details.update({"retried_request_body": copied_body})


def copy_request_for_retry(
    request_data: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: retry transforms a detached copy
    copied: Final = _try_deepcopy(request_data)
    if copied is not None:
        return copied if isinstance(copied, dict) else dict(copied)
    return {k: _deepcopy_best_effort(v) for k, v in request_data.items()}


def copy_messages_for_retry(
    messages: Sequence[_T],
) -> list[_T]:  # mutable-ok: retry transforms a detached copy
    copied: Final = _try_deepcopy(messages)
    if copied is not None:
        return copied if isinstance(copied, list) else list(copied)
    return [_deepcopy_or_keep(item) for item in messages]


def _shares_request_values(logged_body: object, request_body: Mapping[str, object]) -> bool:
    """Whether a retry that edits *request_body* in place would also change *logged_body*: it is the request itself, or
    a logged copy of it (one with its credential headers masked) that still holds the request's own values."""
    if logged_body is request_body:
        return True
    logged: Final = as_str_mapping(logged_body)
    return logged is not None and any(
        logged.get(key) is value for key, value in request_body.items() if isinstance(value, (dict, list))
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
        alias_messages: Final = details.get("messages") is target_messages
        alias_input: Final = details.get("input") is target_messages
        if alias_messages or alias_input:
            copied_messages: Final = _deepcopy_best_effort(target_messages)
            if alias_messages:
                details.update({"messages": copied_messages})
            if alias_input:
                details.update({"input": copied_messages})

    additional_args: Final[object] = details.get("additional_args")
    logged_args: Final = as_str_mapping(additional_args)
    logged_body: Final = logged_args.get("complete_input_dict") if logged_args is not None else None
    if isinstance(additional_args, dict) and _shares_request_values(logged_body, request_body):
        additional_args["complete_input_dict"] = _deepcopy_best_effort(logged_body)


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
