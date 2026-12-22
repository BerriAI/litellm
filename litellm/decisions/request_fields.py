import re
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Final, TypeAlias

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails, InitErrorDetails

import litellm
from litellm.litellm_core_utils.core_helpers import normalize_drop_params
from litellm.litellm_core_utils.get_provider_specific_headers import ProviderSpecificHeaderUtils
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import prompt_cache_breakpoint_for_wire
from litellm.types.utils import ProviderSpecificHeader


def _without_surrounding_whitespace(value: str) -> str:
    return value.strip(" \t")


_HeaderName: TypeAlias = Annotated[str, Field(pattern=r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")]
_HeaderValue: TypeAlias = Annotated[
    str, Field(pattern=r"^[\t\x20-\x7e]*$"), AfterValidator(_without_surrounding_whitespace)
]
_EXTRA_HEADERS_ADAPTER: Final[TypeAdapter[Mapping[str, str] | None]] = TypeAdapter(
    Mapping[_HeaderName, _HeaderValue] | None,
    config=ConfigDict(title="extra_headers", hide_input_in_errors=True),
)
_HEADER_ADAPTER: Final[TypeAdapter[tuple[str, str]]] = TypeAdapter(tuple[_HeaderName, _HeaderValue])
_PROVIDER_SPECIFIC_HEADER_ADAPTER: Final[
    TypeAdapter[ProviderSpecificHeader | tuple[ProviderSpecificHeader, ...] | None]
] = TypeAdapter(ProviderSpecificHeader | tuple[ProviderSpecificHeader, ...] | None)
_HEADER_ENTRIES_ADAPTER: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
_HEADER_LABEL_END: Final = re.compile(r"[\s:]")
_RAW_ENTRIES_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_RAW_FIELDS_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def caller_drops_params(kwargs: Mapping[str, object]) -> bool:
    return normalize_drop_params(kwargs.get("drop_params")) is True


def drops_request_params(kwargs: Mapping[str, object]) -> bool:
    return litellm.drop_params is True or caller_drops_params(kwargs)


def sent_provider_fields(kwargs: Mapping[str, object], names: Sequence[str]) -> Mapping[str, object]:
    return MappingProxyType({name: kwargs[name] for name in names if kwargs.get(name) is not None})


def _valid_header(entry: tuple[object, object]) -> tuple[str, str] | None:
    try:
        return _HEADER_ADAPTER.validate_python(entry)
    except ValidationError:
        return None


def _header_entries(extra_headers: object) -> Mapping[object, object]:
    try:
        return _HEADER_ENTRIES_ADAPTER.validate_python(extra_headers)
    except ValidationError:
        return MappingProxyType({})


def _header_label(name: str | int) -> str:
    return _HEADER_LABEL_END.split(str(name), maxsplit=1)[0]


def _without_full_header_name(detail: ErrorDetails) -> InitErrorDetails:
    loc: Final = detail["loc"]
    return InitErrorDetails(
        type=detail["type"],
        loc=(_header_label(loc[0]), *loc[1:]) if loc else loc,
        input=None,
        ctx=detail.get("ctx", {}),
    )


def _strict_extra_headers(extra_headers: object) -> Mapping[str, str]:
    try:
        return _EXTRA_HEADERS_ADAPTER.validate_python(extra_headers) or MappingProxyType({})
    except ValidationError as error:
        raise ValidationError.from_exception_data(
            error.title, [_without_full_header_name(detail) for detail in error.errors()], hide_input=True
        ) from None


def _request_extra_headers(extra_headers: object, drops_params: bool) -> Mapping[str, str]:
    if not extra_headers:
        return MappingProxyType({})
    if not drops_params:
        return _strict_extra_headers(extra_headers)
    return MappingProxyType(
        dict(header for header in map(_valid_header, _header_entries(extra_headers).items()) if header is not None)
    )


def decisions_outbound_headers(
    extra_headers: object, custom_llm_provider: str, kwargs: Mapping[str, object]
) -> Mapping[str, str]:
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        provider_specific_header=_PROVIDER_SPECIFIC_HEADER_ADAPTER.validate_python(
            kwargs.get("provider_specific_header")
        ),
        custom_llm_provider=custom_llm_provider,
    )
    return MappingProxyType({**_request_extra_headers(extra_headers, drops_request_params(kwargs)), **forwarded})


def _raw_entries(value: object) -> tuple[object, ...] | None:
    try:
        return _RAW_ENTRIES_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _raw_fields(value: object) -> Mapping[str, object] | None:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    try:
        return _RAW_FIELDS_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _raw_part_without_breakpoint(part: object) -> object:
    fields: Final = _raw_fields(part)
    if fields is None:
        return part
    return {key: value for key, value in fields.items() if key != "prompt_cache_breakpoint"}


def _raw_part_with_readable_breakpoint(part: object) -> object:
    fields: Final = _raw_fields(part)
    marker: Final = None if fields is None else fields.get("prompt_cache_breakpoint")
    if fields is None or marker is None:
        return part
    without_breakpoint: Final = {key: value for key, value in fields.items() if key != "prompt_cache_breakpoint"}
    if fields.get("type") in {"input_json", "input_file"}:
        return without_breakpoint
    marker_fields: Final = _raw_fields(marker)
    readable: Final = prompt_cache_breakpoint_for_wire(
        marker if marker_fields is None else marker_fields, drop_params=True
    )
    return without_breakpoint if readable is None else {**without_breakpoint, "prompt_cache_breakpoint": readable}


def _raw_message_with_parts(message: object, raw_part: Callable[[object], object]) -> object:
    fields: Final = _raw_fields(message)
    parts: Final = None if fields is None else _raw_entries(fields.get("content"))
    if fields is None or parts is None:
        return message
    return {**fields, "content": tuple(map(raw_part, parts))}


def _raw_input_with_parts(decision_input: object, raw_part: Callable[[object], object]) -> object:
    messages: Final = _raw_entries(decision_input)
    if messages is None:
        return decision_input
    return tuple(_raw_message_with_parts(message, raw_part) for message in messages)


def without_raw_prompt_cache_breakpoints(decision_input: object) -> object:
    return _raw_input_with_parts(decision_input, _raw_part_without_breakpoint)


def with_readable_raw_prompt_cache_breakpoints(decision_input: object) -> object:
    return _raw_input_with_parts(decision_input, _raw_part_with_readable_breakpoint)
