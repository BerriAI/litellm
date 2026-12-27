from collections.abc import Mapping
from typing import TypeAlias

from pydantic import BaseModel
from typing_extensions import TypeIs  # noqa: TID251  # narrows to object items, which isinstance cannot

_Array: TypeAlias = list[object] | tuple[object, ...]


def is_mapping(value: object) -> TypeIs[Mapping[object, object]]:  # guard-ok: isinstance decides it, items stay object
    return isinstance(value, Mapping)


def is_list(value: object) -> TypeIs[_Array]:  # guard-ok: isinstance decides it, items stay object
    return isinstance(value, (list, tuple))


def as_fields(value: object) -> Mapping[str, object]:
    """The settings a caller sent or a row holds. One sent as null is kept: it clears what is stored."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)
    return {str(key): item for key, item in value.items()} if is_mapping(value) else {}
