from collections.abc import Generator
from contextlib import contextmanager
from typing import Final

_MARK_ATTRIBUTE: Final = "_litellm_agentic_followup_mark"
_FAILED_RESPONSE_ATTRIBUTE: Final = "_litellm_failed_response"


def mark_agentic_followup_failure(error: BaseException) -> None:
    setattr(error, _MARK_ATTRIBUTE, True)


def is_agentic_followup_failure(error: BaseException) -> bool:
    marked: Final[object] = getattr(error, _MARK_ATTRIBUTE, False)
    return marked is True


def mark_failed_response(error: BaseException) -> None:
    setattr(error, _FAILED_RESPONSE_ATTRIBUTE, True)


def is_failed_response(error: BaseException) -> bool:
    return getattr(error, _FAILED_RESPONSE_ATTRIBUTE, False) is True


@contextmanager
def later_round_failures_marked() -> Generator[None]:
    try:
        yield
    except Exception as error:
        if is_failed_response(error):
            mark_agentic_followup_failure(error)
        raise
