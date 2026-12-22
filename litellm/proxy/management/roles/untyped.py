from collections.abc import Mapping
from typing import TypeAlias

from typing_extensions import TypeIs  # noqa: TID251  # narrows to object items, which isinstance cannot

_Array: TypeAlias = list[object] | tuple[object, ...]


def is_mapping(value: object) -> TypeIs[Mapping[object, object]]:  # guard-ok: isinstance decides it, items stay object
    return isinstance(value, Mapping)


def is_list(value: object) -> TypeIs[_Array]:  # guard-ok: isinstance decides it, items stay object
    return isinstance(value, (list, tuple))
