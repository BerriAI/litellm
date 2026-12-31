import re
from bisect import bisect_right
from collections.abc import Iterator, Mapping
from difflib import SequenceMatcher
from functools import cache, reduce
from io import StringIO
from typing import Final, NamedTuple, Protocol

from litellm.litellm_core_utils.guardrail_token_map import TokenMap


class Position(Protocol):
    def __call__(self, index: int, *, right: bool) -> int | None: ...


class _Edit(NamedTuple):
    start: int
    end: int
    new_start: int
    new_end: int


def _shift(index: int, edits: tuple[_Edit, ...], *, right: bool) -> int:
    at: Final = bisect_right(edits, index, key=lambda edit: edit.start)
    if not at:
        return index
    previous: Final = edits[at - 1]
    if index >= previous.end:
        return index + previous.new_end - previous.end
    return previous.new_end if right and index > previous.start else previous.new_start


def _substitutions(text: str, pattern: re.Pattern[str], values: Mapping[str, str]) -> tuple[str, tuple[_Edit, ...]]:
    edits: Final = list[_Edit]()

    def replace(match: re.Match[str]) -> str:
        value: Final = values[match.group()]
        if value == match.group():
            return value
        shift: Final = edits[-1].new_end - edits[-1].end if edits else 0
        start: Final = match.start() + shift
        edits.append(_Edit(match.start(), match.end(), start, start + len(value)))
        return value

    changed: Final = pattern.sub(replace, text)
    return changed, tuple(edits)


def completed_positions(original: str, visible: str, tokens: TokenMap, *, structured: bool) -> Position:
    def passes() -> Iterator[tuple[_Edit, ...]]:
        text = original  # rebind-ok: each guardrail restores the previous guardrail's output
        for lookup in tokens.in_json if structured else tokens.in_text:
            text, edits = _substitutions(text, lookup.pattern, lookup.values)
            if edits:
                yield edits
        if text != visible:
            # Re-encoding a nested JSON string can insert escapes around an already restored value.
            yield tuple(
                _Edit(i, j, k, end)
                for op, i, j, k, end in SequenceMatcher(None, text, visible).get_opcodes()
                if op != "equal"
            )

    steps: Final = tuple(passes())
    length: Final = len(original)

    def position(index: int, *, right: bool) -> int | None:
        if index > length:
            return None
        return reduce(lambda offset, edits: _shift(offset, edits, right=right), steps, index)

    return position


def positions_at_end(original: str, visible: str, tokens: TokenMap, *, structured: bool) -> Position:
    @cache
    def build() -> Position:
        return completed_positions(original, visible, tokens, structured=structured)

    def position(index: int, *, right: bool) -> int | None:
        return build()(index, right=right)

    return position


class _ChangedRun(NamedTuple):
    start: int
    end: int
    visible_start: int
    visible_end: int
    position: Position


class StreamPositions:
    """Only chunks changed by restoration need an offset map. An unfinished alias can span adjacent chunks."""

    def __init__(self, tokens: TokenMap, *, structured: bool) -> None:
        self._tokens: Final = tokens
        self._structured: Final = structured
        self._changes: Final = list[_ChangedRun]()
        self._input: Final = StringIO()
        self._output: Final = StringIO()
        self._seen = 0
        self._released = 0

    def append(self, raw: str, visible: str, *, pending: bool) -> None:
        if self._input.tell() or pending:
            _ = self._input.write(raw)
            _ = self._output.write(visible)
            if not pending:
                self._settled(self._input.getvalue(), self._output.getvalue())
                for buffer in (self._input, self._output):
                    _ = buffer.seek(0)
                    _ = buffer.truncate()
        else:
            self._settled(raw, visible)

    def _settled(self, raw: str, visible: str) -> None:
        end: Final = self._seen + len(raw)
        visible_end: Final = self._released + len(visible)
        if raw != visible:
            mapped: Final = completed_positions(raw, visible, self._tokens, structured=self._structured)
            self._changes.append(_ChangedRun(self._seen, end, self._released, visible_end, mapped))
        self._seen = end
        self._released = visible_end

    def position(self, index: int, *, right: bool) -> int | None:
        if index > self._seen:
            return None
        at: Final = bisect_right(self._changes, index, key=lambda change: change.start)
        if not at:
            return index
        change: Final = self._changes[at - 1]
        if index >= change.end:
            return index + change.visible_end - change.end
        local: Final = change.position(index - change.start, right=right)
        return change.visible_start + local if local is not None else None
