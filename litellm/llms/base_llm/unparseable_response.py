import json
from typing import Final

import httpx
from pydantic import ValidationError


def parse_failure_reason(error: Exception) -> str:
    match error:
        case json.JSONDecodeError():
            return f"JSONDecodeError: {error}"
        case ValidationError():
            error_types: Final = sorted({detail["type"] for detail in error.errors(include_url=False)})
            return f"ValidationError ({', '.join(error_types)})"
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
