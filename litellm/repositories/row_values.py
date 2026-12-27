import json
from collections.abc import Mapping
from datetime import datetime
from typing import Final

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
