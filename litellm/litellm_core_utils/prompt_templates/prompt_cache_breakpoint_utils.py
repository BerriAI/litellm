from collections.abc import Mapping
from typing import Final, Literal, TypeVar

from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm import verbose_logger


class _OpenAIPromptCacheBreakpoint(TypedDict):
    mode: ReadOnly[Literal["explicit"]]
    ttl: NotRequired[ReadOnly[Literal["30m", "12h"]]]


_PROMPT_CACHE_BREAKPOINT: Final = TypeAdapter(_OpenAIPromptCacheBreakpoint)


_AcceptedBreakpointT: Final = TypeVar("_AcceptedBreakpointT", bound=Mapping[str, object])


_BREAKPOINT_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _breakpoint_fields_or_none(value: object) -> Mapping[str, object] | None:
    try:
        return _BREAKPOINT_FIELDS.validate_python(value)
    except ValidationError:
        return None


def _accepted_prompt_cache_breakpoint(
    accepted: TypeAdapter[_AcceptedBreakpointT], marker: object
) -> _AcceptedBreakpointT | None:
    try:
        return accepted.validate_python(marker)
    except ValidationError:
        return None


def prompt_cache_breakpoint_within(
    accepted: TypeAdapter[_AcceptedBreakpointT], marker: object
) -> _AcceptedBreakpointT | None:
    """The client's marker cut down to the ``accepted`` shape: an unsupported ttl is dropped and the mode kept,
    and a marker whose mode the target cannot read is dropped whole."""
    whole: Final = _accepted_prompt_cache_breakpoint(accepted, marker)
    if whole is not None:
        return whole
    fields: Final = _breakpoint_fields_or_none(marker)
    without_ttl: Final = (
        None
        if fields is None
        else _accepted_prompt_cache_breakpoint(accepted, {key: item for key, item in fields.items() if key != "ttl"})
    )
    verbose_logger.debug(
        "Dropping malformed prompt_cache_breakpoint %r under drop_params"
        if without_ttl is None
        else "Dropping the unsupported ttl of prompt_cache_breakpoint %r under drop_params",
        marker,
    )
    return without_ttl


def prompt_cache_breakpoint_for_wire(marker: object, drop_params: bool) -> object:
    if marker is None or not drop_params:
        return marker
    return prompt_cache_breakpoint_within(_PROMPT_CACHE_BREAKPOINT, marker)
