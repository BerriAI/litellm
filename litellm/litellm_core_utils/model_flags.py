"""What model-list rows say about one capability flag: yes, no, or not stated.

A model can sit in the model list under several names, such as a regional row and the plain model row, and a flag is
often written on only one of them. The caller passes every row it consults, in its own order and from whichever source
it reads, so one check serves every reader without changing which rows any of them looks at.
"""

from collections.abc import Iterable, Iterator, Mapping
from typing import Final, TypeAlias

ModelListRow: TypeAlias = Mapping[str, object]


def stated_model_flags(flag: str, rows: Iterable[ModelListRow | None]) -> Iterator[bool]:
    """Each yes or no the rows state for ``flag``, in row order. A missing row or a non-boolean value states nothing."""
    values: Final = (row.get(flag) for row in rows if row is not None)
    return (value for value in values if isinstance(value, bool))


def model_flag(flag: str, rows: Iterable[ModelListRow | None]) -> bool | None:
    """The first yes or no the rows state for ``flag``, or None when no row states it."""
    return next(stated_model_flags(flag, rows), None)
