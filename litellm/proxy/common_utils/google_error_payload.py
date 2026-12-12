"""Shapes the ``error`` object Google's GenAI and Vertex AI clients read: a numeric ``code``, a ``message``,
and the ``google.rpc.Code`` name in ``status``."""

import json
from collections.abc import Mapping
from http import HTTPStatus
from types import MappingProxyType
from typing import Final

from pydantic import JsonValue, TypeAdapter, ValidationError

_GOOGLE_RPC_STATUS: Final = MappingProxyType(
    {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        409: "ABORTED",
        429: "RESOURCE_EXHAUSTED",
        499: "CANCELLED",
        501: "UNIMPLEMENTED",
        503: "UNAVAILABLE",
        504: "DEADLINE_EXCEEDED",
    }
)
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def google_error_body(status_code: int, message: str) -> Mapping[str, object]:
    rpc_status: Final = _GOOGLE_RPC_STATUS.get(
        status_code, "INTERNAL" if status_code >= HTTPStatus.INTERNAL_SERVER_ERROR else "FAILED_PRECONDITION"
    )
    return {"error": {"code": status_code, "message": message, "status": rpc_status}}


def _upstream_error_envelope(body: bytes) -> Mapping[str, JsonValue] | None:
    try:
        parsed: Final = _JSON.validate_json(body)
    except ValidationError:
        return None
    unwrapped: Final = parsed[0] if isinstance(parsed, list) and len(parsed) == 1 else parsed
    return unwrapped if isinstance(unwrapped, dict) and isinstance(unwrapped.get("error"), dict) else None


def google_late_error_frames(error: Mapping[str, object]) -> tuple[bytes, bytes]:
    # @google/genai before 2.32 only raises ApiError for an error that is a bare JSON chunk, the way Google
    # itself answers a failed stream, and yields a `data:` error frame as an empty chunk. SSE parsers
    # ignore the bare line and read the `data:` frame.
    encoded: Final = json.dumps(error).encode()
    return encoded + b"\n\n", b"data: " + encoded + b"\n\n"


def google_late_error_frames_from_body(status_code: int, body: bytes) -> tuple[bytes, bytes]:
    return google_late_error_frames(
        _upstream_error_envelope(body) or google_error_body(status_code, body.decode(errors="replace"))
    )
