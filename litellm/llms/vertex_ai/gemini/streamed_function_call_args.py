import json
import re
from dataclasses import dataclass, replace
from functools import reduce
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import ConfigDict, Field

from litellm._logging import verbose_logger
from litellm.types.llms.base_model import LiteLLMBaseModel

Segment: TypeAlias = str | int
JsonPath: TypeAlias = tuple[Segment, ...]

_PATH: Final = re.compile(r"\$(?:\.[^.\[\]]+|\[\d+\]|\['(?:[^'\\]|\\.)*'\]|\[\"(?:[^\"\\]|\\.)*\"\])*")
_SEGMENT: Final = re.compile(r"\.([^.\[\]]+)|\[(\d+)\]|\['((?:[^'\\]|\\.)*)'\]|\[\"((?:[^\"\\]|\\.)*)\"\]")
_ESCAPE: Final = re.compile(r"\\(.)")


class PartialArg(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    json_path: str = Field(alias="jsonPath")
    string_value: str | None = Field(default=None, alias="stringValue")
    number_value: int | float | None = Field(default=None, alias="numberValue")
    bool_value: bool | None = Field(default=None, alias="boolValue")
    null_value: str | None = Field(default=None, alias="nullValue")
    will_continue: bool = Field(default=False, alias="willContinue")


class StreamedFunctionCall(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    name: str | None = None
    id: str | None = None
    partial_args: tuple[PartialArg, ...] = Field(default=(), alias="partialArgs")
    will_continue: bool = Field(default=False, alias="willContinue")


class StreamedFunctionCallPart(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    function_call: StreamedFunctionCall = Field(alias="functionCall")
    thought_signature: str | None = Field(default=None, alias="thoughtSignature")


@dataclass(frozen=True, slots=True)
class CallHeader:
    name: str
    gemini_id: str | None
    thought_signature: str | None


@dataclass(frozen=True, slots=True)
class ArgumentsFragment:
    index: int
    arguments: str
    header: CallHeader | None


@dataclass(frozen=True, slots=True)
class _Container:
    path: JsonPath
    is_array: bool
    keys: frozenset[str]
    last_position: int


@dataclass(frozen=True, slots=True)
class OpenCall:
    index: int
    containers: tuple[_Container, ...]
    open_string: JsonPath | None


@dataclass(frozen=True, slots=True)
class Advance:
    state: OpenCall | None
    fragments: tuple[ArgumentsFragment, ...]
    next_index: int


@dataclass(frozen=True, slots=True)
class _StringPiece:
    text: str
    continues: bool


@dataclass(frozen=True, slots=True)
class _Scalar:
    json_text: str


@dataclass(frozen=True, slots=True)
class _EmptyContainer:
    is_array: bool


@dataclass(frozen=True, slots=True)
class _NoValue:
    pass


_Value: TypeAlias = _StringPiece | _Scalar | _EmptyContainer
_Leaf: TypeAlias = _Value | _NoValue

_CONTAINER_MARKERS: Final = MappingProxyType(
    {"{}": _EmptyContainer(is_array=False), "[]": _EmptyContainer(is_array=True)}
)


def _segment(match: re.Match[str]) -> Segment:
    dotted, position, single_quoted, double_quoted = match.groups()
    if position is not None:
        return int(position)
    quoted: Final = single_quoted if single_quoted is not None else double_quoted
    return dotted if quoted is None else _ESCAPE.sub(r"\1", quoted)


def parse_json_path(path: str) -> JsonPath | None:
    if _PATH.fullmatch(path) is None:
        return None
    return tuple(_segment(match) for match in _SEGMENT.finditer(path, 1))


def _leaf(arg: PartialArg) -> _Leaf:
    if arg.string_value is not None:
        return _StringPiece(text=arg.string_value, continues=arg.will_continue)
    if arg.number_value is not None:
        return _Scalar(json_text=json.dumps(arg.number_value))
    if arg.bool_value is not None:
        return _Scalar(json_text=json.dumps(arg.bool_value))
    if "null_value" in arg.model_fields_set:
        return _Scalar(json_text="null")
    return _NoValue()


def _target(arg: PartialArg) -> tuple[JsonPath | None, _Leaf]:
    leaf: Final = _leaf(arg)
    marker: Final = _CONTAINER_MARKERS.get(arg.json_path[-2:])
    if marker is None or not isinstance(leaf, _NoValue):
        return parse_json_path(arg.json_path), leaf
    return parse_json_path(arg.json_path[:-2]), marker


def _escaped(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _closing_bracket(container: _Container) -> str:
    return "]" if container.is_array else "}"


def _empty_container(path: JsonPath, is_array: bool) -> _Container:
    return _Container(path=path, is_array=is_array, keys=frozenset(), last_position=-1)


def _has_members(container: _Container) -> bool:
    return container.last_position >= 0 if container.is_array else bool(container.keys)


def _accepts_member(container: _Container, segment: Segment) -> bool:
    if isinstance(segment, int):
        return container.is_array and segment > container.last_position
    return not container.is_array and segment not in container.keys


def _open_ancestors(state: OpenCall, path: JsonPath) -> tuple[_Container, ...]:
    return tuple(container for container in state.containers if path[: len(container.path)] == container.path)


def _completes_open_container(state: OpenCall, path: JsonPath, leaf: _Leaf) -> bool:
    return isinstance(leaf, _EmptyContainer) and any(
        container.path == path and container.is_array == leaf.is_array for container in state.containers
    )


def _appendable(state: OpenCall, path: JsonPath) -> bool:
    parent: Final = _open_ancestors(state, path)[-1]
    return len(path) > len(parent.path) and _accepts_member(parent, path[len(parent.path)])


def _end_string(state: OpenCall) -> tuple[OpenCall, str]:
    if state.open_string is None:
        return state, ""
    return replace(state, open_string=None), '"'


def _with_member(container: _Container, segment: Segment) -> tuple[_Container, str]:
    separator: Final = ", " if _has_members(container) else ""
    if isinstance(segment, int):
        return replace(container, last_position=segment), separator
    return replace(container, keys=container.keys | {segment}), separator + json.dumps(
        segment, ensure_ascii=False
    ) + ": "


def _descend(step: tuple[OpenCall, str], segment: Segment, path: JsonPath) -> tuple[OpenCall, str]:
    state, text = step
    parent, member = _with_member(state.containers[-1], segment)
    child_path: Final = (*parent.path, segment)
    if child_path == path:
        return replace(state, containers=(*state.containers[:-1], parent)), text + member
    child_is_array: Final = isinstance(path[len(child_path)], int)
    return (
        replace(state, containers=(*state.containers[:-1], parent, _empty_container(child_path, child_is_array))),
        text + member + ("[" if child_is_array else "{"),
    )


def _move_to(state: OpenCall, path: JsonPath) -> tuple[OpenCall, str]:
    kept: Final = _open_ancestors(state, path)
    closed: Final = state.containers[len(kept) :]
    closing_text: Final = "".join(_closing_bracket(container) for container in reversed(closed))
    new_segments: Final = path[len(kept[-1].path) :]
    return reduce(
        lambda step, segment: _descend(step, segment, path),
        new_segments,
        (replace(state, containers=kept), closing_text),
    )


def _string_piece_text(piece: _StringPiece) -> str:
    return _escaped(piece.text) + ("" if piece.continues else '"')


def _continue_string(state: OpenCall, leaf: _Leaf, json_path: str) -> tuple[OpenCall, str]:
    match leaf:
        case _StringPiece():
            return (state if leaf.continues else replace(state, open_string=None)), _string_piece_text(leaf)
        case _NoValue():
            return replace(state, open_string=None), '"'
        case _Scalar() | _EmptyContainer():
            verbose_logger.warning("Gemini streamed a non-string value into the open string at %s; dropped", json_path)
            return state, ""


def _write_leaf(state: OpenCall, path: JsonPath, leaf: _Value) -> tuple[OpenCall, str]:
    ended, ended_text = _end_string(state)
    moved, moved_text = _move_to(ended, path)
    match leaf:
        case _StringPiece():
            opened: Final = replace(moved, open_string=path) if leaf.continues else moved
            return opened, ended_text + moved_text + '"' + _string_piece_text(leaf)
        case _Scalar():
            return moved, ended_text + moved_text + leaf.json_text
        case _EmptyContainer():
            return moved, ended_text + moved_text + ("[]" if leaf.is_array else "{}")


def _write(step: tuple[OpenCall, str], arg: PartialArg) -> tuple[OpenCall, str]:
    state, text = step
    path, leaf = _target(arg)
    if path is not None and path == state.open_string:
        continued, continued_text = _continue_string(state, leaf, arg.json_path)
        return continued, text + continued_text
    if path is not None and _completes_open_container(state, path, leaf):
        return state, text
    if path is None or isinstance(leaf, _NoValue) or not _appendable(state, path):
        verbose_logger.warning("Gemini streamed an argument at %s that cannot be appended; dropped", arg.json_path)
        return state, text
    written, written_text = _write_leaf(state, path, leaf)
    return written, text + written_text


def _write_all(state: OpenCall, args: tuple[PartialArg, ...]) -> tuple[OpenCall, str]:
    return reduce(_write, args, (state, ""))


def _closing_text(state: OpenCall) -> str:
    ended, ended_text = _end_string(state)
    return ended_text + "".join(_closing_bracket(container) for container in reversed(ended.containers))


def close(state: OpenCall) -> ArgumentsFragment:
    return ArgumentsFragment(index=state.index, arguments=_closing_text(state), header=None)


def _started(index: int) -> OpenCall:
    return OpenCall(index=index, containers=(_empty_container((), is_array=False),), open_string=None)


def _start(state: OpenCall | None, part: StreamedFunctionCallPart, name: str, next_index: int) -> Advance:
    call: Final = part.function_call
    previous: Final = () if state is None else (close(state),)
    written, text = _write_all(_started(next_index), call.partial_args)
    header: Final = CallHeader(name=name, gemini_id=call.id, thought_signature=part.thought_signature)
    if call.will_continue:
        opening: Final = ArgumentsFragment(index=next_index, arguments="{" + text, header=header)
        return Advance(state=written, fragments=(*previous, opening), next_index=next_index + 1)
    whole: Final = ArgumentsFragment(index=next_index, arguments="{" + text + _closing_text(written), header=header)
    return Advance(state=None, fragments=(*previous, whole), next_index=next_index + 1)


def advance(state: OpenCall | None, part: StreamedFunctionCallPart, next_index: int) -> Advance:
    call: Final = part.function_call
    if call.name is not None:
        return _start(state, part, call.name, next_index)
    if state is None:
        if call.partial_args:
            verbose_logger.warning("Gemini streamed function call arguments without an open call; dropped")
        return Advance(state=None, fragments=(), next_index=next_index)
    written, text = _write_all(state, call.partial_args)
    if call.will_continue:
        fragments: Final = (ArgumentsFragment(index=state.index, arguments=text, header=None),) if text else ()
        return Advance(state=written, fragments=fragments, next_index=next_index)
    final: Final = ArgumentsFragment(index=state.index, arguments=text + _closing_text(written), header=None)
    return Advance(state=None, fragments=(final,), next_index=next_index)
