import json
import re
import traceback
from collections.abc import Sequence
from pathlib import PurePath
from typing import Final, Protocol

import httpx
from pydantic import ValidationError
from pydantic_core import InitErrorDetails

from litellm.litellm_core_utils.error_wording import mentions_context_window_exceeded, mentions_rate_limit

_FIELD_NAME: Final = re.compile(r"[A-Za-z_][\w\-\[\],]{0,63}")
_MAX_LISTED_PROBLEMS: Final = 5


class UnparseableReplyError(ValueError):
    pass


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


def reply_wording_note(reply: object) -> str:
    match reply:
        case str() as text if not text.lstrip().startswith(("{", "[")):
            return "".join(
                (
                    "; the reply text reads as a rate limit" if mentions_rate_limit(text) else "",
                    "; the reply text says the input is longer than the model's context length"
                    if mentions_context_window_exceeded(text)
                    else "",
                )
            )
        case _:
            return ""


def unparseable_response_message(response: ProviderReply, reason: Exception | str) -> str:
    if response.is_error:
        return response.text
    details: Final = ", ".join((*response.headers.get_list("content-type"), f"{len(response.content)} bytes"))
    reason_text: Final = reason if isinstance(reason, str) else parse_failure_reason(reason)
    return (
        f"The provider's {response.status_code} response could not be parsed ({details}): "
        f"{reason_text}{reply_wording_note(response.text)}"
    )
