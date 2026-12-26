from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, TypeVar

from litellm.proxy._types import ProxyException

SESSION_ERROR_HEADER: Final = "x-litellm-error"
ANSWERED_BY_HEADER: Final = "x-litellm-answered-by"

SessionErrorCode: TypeAlias = Literal[
    "session_expired",
    "route_not_allowed",
    "request_not_allowed",
    "model_not_allowed",
    "session_start_not_allowed",
    "person_not_allowed",
    "session_not_found",
    "session_policy_unavailable",
    "service_not_in_session",
    "invalid_path",
    "body_too_large",
    "credential_unavailable",
    "api_unreachable",
    "api_timeout",
]

_STATUS: Final[Mapping[SessionErrorCode, int]] = MappingProxyType(
    {
        "session_expired": 401,
        "route_not_allowed": 403,
        "request_not_allowed": 403,
        "model_not_allowed": 403,
        "session_start_not_allowed": 403,
        "person_not_allowed": 403,
        "session_not_found": 404,
        "session_policy_unavailable": 503,
        "service_not_in_session": 403,
        "invalid_path": 400,
        "body_too_large": 413,
        "credential_unavailable": 503,
        "api_unreachable": 502,
        "api_timeout": 504,
    }
)


@dataclass(frozen=True, slots=True)
class SessionRefusal:
    code: SessionErrorCode
    message: str


def refusal_status(refusal: SessionRefusal) -> int:
    return _STATUS[refusal.code]


def session_exception(refusal: SessionRefusal) -> ProxyException:
    return ProxyException(
        message=refusal.message,
        type=refusal.code,
        param=None,
        code=refusal_status(refusal),
        headers={SESSION_ERROR_HEADER: refusal.code, ANSWERED_BY_HEADER: "litellm"},
        keep_status=True,
    )


AnswerT = TypeVar("AnswerT")


def unless_refused(answer: AnswerT | SessionRefusal) -> AnswerT:
    """The answer to send, or the refusal raised as the error a caller gets."""
    if isinstance(answer, SessionRefusal):
        raise session_exception(answer)
    return answer
