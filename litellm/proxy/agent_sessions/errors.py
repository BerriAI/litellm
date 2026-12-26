from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, TypeVar

from litellm.proxy._types import ProxyException

AnswerT = TypeVar("AnswerT")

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
    "approval_required",
    "approval_not_found",
    "credential_not_connected",
    "credential_unavailable",
    "api_unreachable",
    "api_timeout",
    "too_many_connections",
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
        "approval_required": 403,
        "approval_not_found": 404,
        "credential_not_connected": 412,
        "credential_unavailable": 503,
        "api_unreachable": 502,
        "api_timeout": 504,
        "too_many_connections": 429,
    }
)


@dataclass(frozen=True, slots=True)
class SessionRefusal:
    code: SessionErrorCode
    message: str
    connect_url: str | None = None
    approval_id: str | None = None


class _SessionException(ProxyException):
    """An error body that also says what to do next, for the refusals a person can clear."""

    def __init__(self, refusal: SessionRefusal) -> None:
        super().__init__(
            message=refusal.message,
            type=refusal.code,
            param=None,
            code=refusal_status(refusal),
            headers={SESSION_ERROR_HEADER: refusal.code, ANSWERED_BY_HEADER: "litellm"},
            keep_status=True,
        )
        named: Final = (("connect_url", refusal.connect_url), ("approval_id", refusal.approval_id))
        self.next_step: Final = MappingProxyType({name: value for name, value in named if value is not None})

    def to_dict(self) -> dict[str, object]:  # mutable-ok: the base class hands out a dict
        return {**super().to_dict(), **self.next_step}  # pyright: ignore[reportUnknownMemberType]  # untyped in the base


def refusal_status(refusal: SessionRefusal) -> int:
    return _STATUS[refusal.code]


def session_exception(refusal: SessionRefusal) -> ProxyException:
    return _SessionException(refusal)


def unless_refused(answer: AnswerT | SessionRefusal) -> AnswerT:
    if isinstance(answer, SessionRefusal):
        raise session_exception(answer)
    return answer
