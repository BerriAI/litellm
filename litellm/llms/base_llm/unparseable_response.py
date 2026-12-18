import json
import re
import traceback
from collections.abc import Mapping, Sequence
from pathlib import PurePath
from typing import Final, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from pydantic_core import InitErrorDetails

from litellm.litellm_core_utils.error_wording import (
    mentions_context_window_exceeded,
    mentions_invalid_api_key,
    mentions_overloaded,
    mentions_rate_limit,
    mentions_timeout,
)

_FIELD_NAME: Final = re.compile(r"[A-Za-z_][\w\-\[\],]{0,63}")
_MAX_LISTED_PROBLEMS: Final = 5
_TEXT_PAGE_NOTES: Final = (
    (mentions_rate_limit, "; the reply text reads as a rate limit"),
    (mentions_context_window_exceeded, "; the reply text says the input is longer than the model's context length"),
    (mentions_timeout, "; the reply text says Request timed out"),
    (mentions_overloaded, "; the reply text says the provider is Overloaded"),
    (mentions_invalid_api_key, "; the reply text says Invalid API Key"),
)


class UnparseableReplyError(ValueError):
    def __init__(self, message: str, provider_status_code: int | None = None) -> None:
        super().__init__(message)
        self.provider_status_code: Final = provider_status_code


class ProviderReply(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def is_error(self) -> bool: ...

    @property
    def headers(self) -> httpx.Headers: ...

    @property
    def content(self) -> bytes: ...

    @property
    def text(self) -> str: ...


def _safe_location(location: Sequence[int | str]) -> tuple[int | str, ...]:
    return tuple(part if isinstance(part, int) or _FIELD_NAME.fullmatch(part) else "?" for part in location)


def _field_path(location: Sequence[int | str]) -> str:
    return ".".join(str(part) for part in _safe_location(location))


def _validation_problems(error: ValidationError) -> str:
    problems: Final = sorted(
        {
            f"{detail['type']} at {_field_path(detail['loc'])}" if detail["loc"] else detail["type"]
            for detail in error.errors(include_url=False)
        }
    )
    unlisted: Final = len(problems) - _MAX_LISTED_PROBLEMS
    listed: Final = "; ".join(problems[:_MAX_LISTED_PROBLEMS])
    return f"{listed}; and {unlisted} more" if unlisted > 0 else listed


def without_reply_content(error: ValidationError) -> ValidationError:
    return ValidationError.from_exception_data(
        error.title,
        [
            InitErrorDetails(
                type=detail["type"], loc=_safe_location(detail["loc"]), input=None, ctx=detail.get("ctx", {})
            )
            for detail in error.errors(include_url=False)
        ],
        hide_input=True,
    )


def parse_failure_reason(error: Exception) -> str:
    match error:
        case UnparseableReplyError():
            return str(error)
        case json.JSONDecodeError():
            return f"JSONDecodeError: {error}"
        case ValidationError():
            return f"ValidationError ({_validation_problems(error)})"
        case KeyError(args=(str() as key,)) if _FIELD_NAME.fullmatch(key):
            return f"KeyError: {key!r}"
        case httpx.HTTPError():
            return f"{type(error).__name__}: {error}"
        case _:
            return f"{type(error).__name__}{_raised_at(error)}"


def _raised_at(error: Exception) -> str:
    frames: Final = traceback.extract_tb(error.__traceback__)
    if not frames:
        return ""
    return f" in {frames[-1].name} ({PurePath(frames[-1].filename).name})"


class _ProviderErrorReply(BaseModel):
    model_config = ConfigDict(frozen=True)

    error: Mapping[str, JsonValue] | str


def _provider_error(reply: object) -> Mapping[str, JsonValue] | str | None:
    try:
        parsed: Final = (
            _ProviderErrorReply.model_validate_json(reply)
            if isinstance(reply, str)
            else _ProviderErrorReply.model_validate(reply)
        )
    except ValidationError:
        return None
    return parsed.error or None


def reply_wording_note(reply: object) -> str:
    error: Final = _provider_error(reply)
    if error is not None:
        return f"; the reply holds the provider's error {json.dumps(error, ensure_ascii=False)}"
    if not isinstance(reply, str) or reply.lstrip().startswith(("{", "[")):
        return ""
    return "".join(note for mentions, note in _TEXT_PAGE_NOTES if mentions(reply))


def unparseable_response_message(response: ProviderReply, reason: Exception | str) -> str:
    if response.is_error:
        return response.text
    content_types: Final = response.headers.get_list("content-type")
    details: Final = ", ".join((*content_types, f"{len(response.content)} bytes"))
    reason_text: Final = reason if isinstance(reason, str) else parse_failure_reason(reason)
    is_event_stream: Final = any(value.lower().startswith("text/event-stream") for value in content_types)
    note: Final = "" if is_event_stream else reply_wording_note(response.text)
    return f"The provider's {response.status_code} response could not be parsed ({details}): {reason_text}{note}"
