from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, TypeVar

from litellm.proxy._types import ProxyException

SESSION_ERROR_HEADER: Final = "x-litellm-error"

SessionErrorCode: TypeAlias = Literal[
    "session_expired",
    "route_not_allowed",
    "request_not_allowed",
    "model_not_allowed",
    "session_start_not_allowed",
    "person_not_allowed",
    "session_not_found",
    "session_policy_unavailable",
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
    }
)


@dataclass(frozen=True, slots=True)
class SessionRefusal:
    code: SessionErrorCode
    message: str


def session_exception(refusal: SessionRefusal) -> ProxyException:
    return ProxyException(
        message=refusal.message,
        type=refusal.code,
        param=None,
        code=_STATUS[refusal.code],
        headers={SESSION_ERROR_HEADER: refusal.code},
        keep_status=True,
    )


AnswerT = TypeVar("AnswerT")


def unless_refused(answer: AnswerT | SessionRefusal) -> AnswerT:
    """The answer to send, or the refusal raised as the error a caller gets."""
    if isinstance(answer, SessionRefusal):
        raise session_exception(answer)
    return answer
