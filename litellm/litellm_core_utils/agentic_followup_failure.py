from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final

_MARK_ATTRIBUTE: Final = "_litellm_agentic_followup_mark"
_FAILED_RESPONSE_ATTRIBUTE: Final = "_litellm_failed_response"
_IN_LATER_ROUND: Final[ContextVar[bool]] = ContextVar("litellm_in_agentic_later_round", default=False)


def mark_agentic_followup_failure(error: BaseException) -> None:
    setattr(error, _MARK_ATTRIBUTE, True)


def is_agentic_followup_failure(error: BaseException) -> bool:
    marked: Final[object] = getattr(error, _MARK_ATTRIBUTE, False)
    return marked is True


def mark_failed_response(error: BaseException) -> None:
    setattr(error, _FAILED_RESPONSE_ATTRIBUTE, True)
    if _IN_LATER_ROUND.get():
        mark_agentic_followup_failure(error)


def is_failed_response(error: BaseException) -> bool:
    return getattr(error, _FAILED_RESPONSE_ATTRIBUTE, False) is True


@contextmanager
def later_round_failures_marked() -> Generator[None]:
    in_later_round: Final = _IN_LATER_ROUND.set(True)
    try:
        yield
    except Exception as error:
        if is_failed_response(error):
            mark_agentic_followup_failure(error)
        raise
    finally:
        _IN_LATER_ROUND.reset(in_later_round)
