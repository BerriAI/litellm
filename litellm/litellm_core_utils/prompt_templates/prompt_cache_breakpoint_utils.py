from collections.abc import Mapping
from typing import Final, Literal, TypeVar, cast  # noqa: TID251  # Preserves _MarkedT message type across dict rebuild

from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm import verbose_logger
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    with_prompt_cache_breakpoint,
    without_prompt_cache_breakpoints,
)

_MarkedT: Final = TypeVar("_MarkedT", bound=Mapping[str, object])


class _OpenAIPromptCacheBreakpoint(TypedDict):
    mode: ReadOnly[Literal["explicit"]]
    ttl: NotRequired[ReadOnly[Literal["30m", "12h"]]]


class _ChatCompletionPromptCacheBreakpoint(TypedDict):
    mode: ReadOnly[Literal["explicit"]]


_PROMPT_CACHE_BREAKPOINT: Final = TypeAdapter(_OpenAIPromptCacheBreakpoint)
_CHAT_COMPLETION_PROMPT_CACHE_BREAKPOINT: Final = TypeAdapter(_ChatCompletionPromptCacheBreakpoint)
_BREAKPOINT_BLOCKS: Final = TypeAdapter(list[object])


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


def chat_completion_prompt_cache_breakpoint_for_wire(marker: object, drop_params: bool) -> object:
    if marker is None or not drop_params:
        return marker
    return prompt_cache_breakpoint_within(_CHAT_COMPLETION_PROMPT_CACHE_BREAKPOINT, marker)


def _part_with_chat_completion_prompt_cache_breakpoint(part: object) -> object:
    if not isinstance(part, Mapping):
        return part
    fields: Final = _BREAKPOINT_FIELDS.validate_python(part)
    marker: Final = fields.get("prompt_cache_breakpoint")
    if marker is None:
        return fields
    unmarked: Final = {key: item for key, item in fields.items() if key != "prompt_cache_breakpoint"}
    return with_prompt_cache_breakpoint(unmarked, chat_completion_prompt_cache_breakpoint_for_wire(marker, True))


def chat_completion_prompt_cache_breakpoints_for_wire(message: _MarkedT, drop_params: bool) -> _MarkedT:
    content: Final = message.get("content")
    if not drop_params or not isinstance(content, list):
        return message
    parts: Final = [
        _part_with_chat_completion_prompt_cache_breakpoint(part) for part in _BREAKPOINT_BLOCKS.validate_python(content)
    ]
    return cast(_MarkedT, {**message, "content": parts})  # cast-ok: same message shape with its parts' markers trimmed


def with_only_content_part_prompt_cache_breakpoints(message: _MarkedT) -> _MarkedT:
    """A message keeping only its content parts' ``prompt_cache_breakpoint``, cut down to what chat completions
    accepts. The message's own marker, its tool calls' and a tool result's parts' are removed."""
    stripped: Final = without_prompt_cache_breakpoints(message)
    content: Final = message.get("content")
    if message.get("role") == "tool" or not isinstance(content, list):
        return stripped
    marked: Final = cast(_MarkedT, {**stripped, "content": content})  # cast-ok: same message shape, parts restored
    return chat_completion_prompt_cache_breakpoints_for_wire(marked, True)
