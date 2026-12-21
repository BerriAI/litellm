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


def _rpc_status(status_code: int) -> str:
    return _GOOGLE_RPC_STATUS.get(
        status_code, "INTERNAL" if status_code >= HTTPStatus.INTERNAL_SERVER_ERROR else "FAILED_PRECONDITION"
    )


def google_error_body(status_code: int, message: str) -> Mapping[str, object]:
    return {"error": {"code": status_code, "message": message, "status": _rpc_status(status_code)}}


def _upstream_error_envelope(body: bytes) -> Mapping[str, JsonValue] | None:
    try:
        parsed: Final = _JSON.validate_json(body)
    except ValidationError:
        return None
    unwrapped: Final = parsed[0] if isinstance(parsed, list) and len(parsed) == 1 else parsed
    return unwrapped if isinstance(unwrapped, dict) and isinstance(unwrapped.get("error"), dict) else None


def google_late_error_chunk(error: Mapping[str, object]) -> bytes:
    # A bare JSON chunk with no `data:` prefix, the way Google itself answers a failed stream.
    # @google/genai before 2.32 only raises ApiError for that, and yields a `data:` error frame as an empty chunk.
    return json.dumps(error).encode() + b"\n\n"


def _with_numeric_code(envelope: Mapping[str, JsonValue], status_code: int) -> Mapping[str, object]:
    error: Final = envelope["error"]
    if not isinstance(error, dict):
        return envelope
    upstream_code: Final = error.get("code")
    if type(upstream_code) is int and upstream_code >= HTTPStatus.BAD_REQUEST:
        return envelope
    code: Final = status_code if status_code >= HTTPStatus.BAD_REQUEST else int(HTTPStatus.BAD_REQUEST)
    return {**envelope, "error": {"status": _rpc_status(code), **error, "code": code}}


def google_late_body_chunk(status_code: int, body: bytes) -> bytes:
    envelope: Final = _upstream_error_envelope(body)
    if envelope is not None:
        return google_late_error_chunk(_with_numeric_code(envelope, status_code))
    if status_code < HTTPStatus.BAD_REQUEST:
        return b"data: " + (body or b"{}") + b"\n\n"
    return google_late_error_chunk(google_error_body(status_code, body.decode(errors="replace")))
