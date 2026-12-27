import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Final, TypeVar

from litellm.repositories.rust_database import utc


def _encoded(value: object, json_field: bool) -> object:
    if value is None:
        return None
    if json_field:
        if isinstance(value, str):
            return value
        from prisma import Json

        return json.dumps(value.data if isinstance(value, Json) else value, allow_nan=False)
    if isinstance(value, datetime):
        return utc(value).isoformat(timespec="milliseconds")
    if isinstance(value, Mapping):
        raise TypeError("A field assignment cannot contain a nested write or an arithmetic operation")
    return value


def encode_fields(values: Mapping[str, object], fields: tuple[str, ...], json_fields: tuple[str, ...] = ()) -> str:
    if not values.keys() <= set(fields):
        raise ValueError("Unexpected field in database write")
    payload: Final = {key: _encoded(value, key in json_fields) for key, value in values.items()}
    return json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


_Row = TypeVar("_Row")


async def insert_or_read(
    insert: Callable[[], Awaitable[_Row | None]], read: Callable[[], Awaitable[_Row | None]]
) -> _Row:
    for _ in range(2):
        if (inserted := await insert()) is not None:
            return inserted
        if (existing := await read()) is not None:
            return existing
    raise RuntimeError("Row repeatedly deleted during creation")


def without_identity(values: Mapping[str, object], column: str, identity: str) -> Mapping[str, object]:
    if values.get(column, identity) != identity:
        raise ValueError(f"Conflicting {column} for database write")
    return {key: value for key, value in values.items() if key != column}
