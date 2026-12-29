from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, TypeAdapter

from litellm.decisions.call import caller_provider_fields

CallerFormat: TypeAlias = Literal["system_one", "openai"]

_CLIPS: Final = ("audio", "videos", "documents")
SYSTEM_ONE_ONLY_FIELDS: Final = ("state", "images", "assets")
FORMAT_FIELDS: Final[Mapping[CallerFormat, tuple[str, ...]]] = MappingProxyType(
    {
        "system_one": ("state", "questions", "images", "assets", *_CLIPS),
        "openai": ("input", "questions", *_CLIPS, "prompt_cache_key", "prompt_cache_options"),
    }
)
_MAPPING: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
_SEQUENCE: Final[TypeAdapter[Sequence[object]]] = TypeAdapter(Sequence[object])


def body_format(request: Mapping[str, object]) -> CallerFormat:
    return "system_one" if "state" in request else "openai"


def native_body(request: Mapping[str, object]) -> Mapping[str, object]:
    names: Final = ("model", "safety_identifier", *FORMAT_FIELDS[body_format(request)])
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
