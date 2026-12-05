from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm.types.utils import Usage

ServedRound: TypeAlias = tuple[Usage, float]

_MARK_ATTRIBUTE: Final = "_litellm_agentic_followup_mark"
_FAILED_RESPONSE_ATTRIBUTE: Final = "_litellm_failed_response"
_IN_LATER_ROUND: Final[ContextVar[bool]] = ContextVar("litellm_in_agentic_later_round", default=False)


@dataclass(frozen=True, slots=True)
class _ServedRoundsMark:
    served_rounds: tuple[ServedRound, ...]


def _mark_of(error: BaseException, attribute: str = _MARK_ATTRIBUTE) -> _ServedRoundsMark | None:
    mark: Final[object] = getattr(error, attribute, None)
    return mark if isinstance(mark, _ServedRoundsMark) else None


def mark_agentic_followup_failure(error: BaseException, served_rounds: tuple[ServedRound, ...]) -> None:
    setattr(error, _MARK_ATTRIBUTE, _ServedRoundsMark(served_rounds))


def is_agentic_followup_failure(error: BaseException) -> bool:
    return _mark_of(error) is not None


def rounds_served_before(error: BaseException) -> tuple[ServedRound, ...]:
    mark: Final = _mark_of(error) or _mark_of(error, _FAILED_RESPONSE_ATTRIBUTE)
    return () if mark is None else mark.served_rounds


def bills_served_rounds(error: BaseException) -> bool:
    return is_agentic_followup_failure(error) or bool(rounds_served_before(error))


def mark_failed_response(error: BaseException, served_rounds: tuple[ServedRound, ...]) -> None:
    setattr(error, _FAILED_RESPONSE_ATTRIBUTE, _ServedRoundsMark(served_rounds))
    if _IN_LATER_ROUND.get():
        mark_agentic_followup_failure(error, served_rounds)


def is_failed_response(error: BaseException) -> bool:
    return _mark_of(error, _FAILED_RESPONSE_ATTRIBUTE) is not None


def carry_agentic_followup_mark(source: BaseException, mapped: BaseException) -> None:
    if mapped is not source and is_agentic_followup_failure(source):
        mark_agentic_followup_failure(mapped, rounds_served_before(source))


@contextmanager
def later_round_failures_marked() -> Generator[None]:
    in_later_round: Final = _IN_LATER_ROUND.set(True)
    try:
        yield
    finally:
        _IN_LATER_ROUND.reset(in_later_round)
