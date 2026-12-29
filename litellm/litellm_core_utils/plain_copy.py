from __future__ import annotations

import copy
from types import NoneType
from typing import Final, TypeVar, cast  # noqa: TID251  # an exact type check does not narrow object

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH

T = TypeVar("T")

_SHARED: Final = frozenset((str, int, float, bool, NoneType, bytes))


def copy_plain(value: T) -> T:
    """``copy.deepcopy`` for acyclic JSON-shaped data, without its per-value bookkeeping.

    Anything that is not exactly a dict, a list or a scalar, or is nested past ``DEFAULT_MAX_RECURSE_DEPTH``,
    goes to ``copy.deepcopy``. An object reachable twice is copied twice.
    """
    return cast(T, _copied(value))  # cast-ok: every branch returns a value of the type it was given


def _copied(value: object, depth: int = 0) -> object:
    kind: Final = type(value)
    if kind in _SHARED:
        return value
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return copy.deepcopy(value)
    if kind is dict:
        items: Final = cast("dict[object, object]", value)  # cast-ok: kind is exactly dict
        return {key: item if type(item) in _SHARED else _copied(item, depth + 1) for key, item in items.items()}
    if kind is list:
        entries: Final = cast("list[object]", value)  # cast-ok: kind is exactly list
        return [item if type(item) in _SHARED else _copied(item, depth + 1) for item in entries]
    return copy.deepcopy(value)
