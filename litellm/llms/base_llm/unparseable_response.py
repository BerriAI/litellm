import json
import re
from collections.abc import Sequence
from typing import Final

import httpx
from pydantic import ValidationError
from pydantic_core import InitErrorDetails

_FIELD_NAME: Final = re.compile(r"[A-Za-z_][\w\-\[\],]{0,63}")
_MAX_LISTED_PROBLEMS: Final = 5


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
        case json.JSONDecodeError():
            return f"JSONDecodeError: {error}"
        case ValidationError():
            return f"ValidationError ({_validation_problems(error)})"
        case KeyError(args=(str() as key,)) if _FIELD_NAME.fullmatch(key):
            return f"KeyError: {key!r}"
        case httpx.HTTPError():
            return f"{type(error).__name__}: {error}"
        case _:
            return type(error).__name__


def unparseable_response_message(response: httpx.Response, reason: Exception | str) -> str:
    if response.is_error:
        return response.text
    content_type: Final = ", ".join(response.headers.get_list("content-type")) or "no content-type"
    reason_text: Final = reason if isinstance(reason, str) else parse_failure_reason(reason)
    return (
        f"The provider's {response.status_code} response could not be parsed "
        f"({content_type}, {len(response.content)} bytes): {reason_text}"
    )
