from collections.abc import Sequence
from typing import Protocol, overload

from litellm.litellm_core_utils.attribute_shapes import require_attributes


def as_object_list(value: object) -> Sequence[object] | None:
    return value if isinstance(value, list) else None


def length_of(value: object) -> int:
    return len(value)  # pyright: ignore[reportArgumentType]  # len() raises its own TypeError


def joined(separator: str, parts: object) -> str:
    return separator.join(parts)  # pyright: ignore[reportArgumentType]  # join raises its own TypeError


class SupportsGet(Protocol):
    @overload
    def get(self, key: str, /) -> object: ...

    @overload
    def get(self, key: str, default: object, /) -> object: ...


def require_get(value: object) -> SupportsGet:
    return require_attributes(value, SupportsGet, "get")


def subscript(value: object, key: object) -> object:
    return value[key]  # pyright: ignore[reportIndexIssue, reportUnknownVariableType]  # [] raises its own TypeError
