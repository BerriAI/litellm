from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class Blocked:
    message: str
    screening_id: str | None = None


@dataclass(frozen=True, slots=True)
class ScreeningFailed:
    """The call couldn't be screened, or its verdict couldn't be applied."""

    message: str
    screening_id: str | None = None


@dataclass(frozen=True, slots=True)
class ScreeningUnavailable:
    """Check Point couldn't be reached, timed out or failed on its side, so `unreachable_fallback` applies."""

    message: str
    screening_id: str | None = None


Failure: TypeAlias = Blocked | ScreeningFailed | ScreeningUnavailable
