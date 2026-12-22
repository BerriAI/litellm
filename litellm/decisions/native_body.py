from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, TypeAdapter

from litellm.decisions.call import caller_provider_fields

_SHARED_FIELDS: Final = ("model", "questions", "safety_identifier", "audio", "videos", "documents")
_SYSTEM_ONE_FIELDS: Final = (*_SHARED_FIELDS, "state", "images", "assets")
_OPENAI_FIELDS: Final = (*_SHARED_FIELDS, "input", "prompt_cache_key", "prompt_cache_options")
_MAPPING: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
_SEQUENCE: Final[TypeAdapter[Sequence[object]]] = TypeAdapter(Sequence[object])


def is_system_one(request: Mapping[str, object]) -> bool:
    return "state" in request


def native_body(request: Mapping[str, object]) -> Mapping[str, object]:
    names: Final = _SYSTEM_ONE_FIELDS if is_system_one(request) else _OPENAI_FIELDS
    fields: Final = {**caller_provider_fields(request), **{name: request.get(name) for name in names}}
    return {name: _plain(value) for name, value in fields.items() if value is not None}


def _plain(value: object) -> object:
    match value:
        case BaseModel():
            return value.model_dump(mode="json", exclude_none=True)
        case Mapping():
            return {key: _plain(item) for key, item in _MAPPING.validate_python(value).items()}
        case list() | tuple() | MappingProxyType():
            return [_plain(item) for item in _SEQUENCE.validate_python(value)]
        case _:
            return value
