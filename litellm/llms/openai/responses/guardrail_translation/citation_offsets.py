from difflib import SequenceMatcher
from functools import cache
from typing import Final, Protocol

from litellm.litellm_core_utils.guardrail_token_map import StreamingTokenText, TextEdit, TokenMap, shifted_text_offset


class Position(Protocol):
    def __call__(self, index: int, *, right: bool) -> int | None: ...


def completed_positions(original: str, visible: str, tokens: TokenMap, *, structured: bool) -> Position:
    cursor: Final = StreamingTokenText(tokens, as_json=structured, track_offsets=True)
    simple: Final = cursor.append(original) + cursor.finish()
    if simple == visible:
        return cursor.position
    # A nested JSON string can be re-encoded after its placeholders have been restored.
    escapes: Final = tuple(
        TextEdit(i, j, k, end)
        for op, i, j, k, end in SequenceMatcher(None, simple, visible).get_opcodes()
        if op != "equal"
    )

    def position(index: int, *, right: bool) -> int | None:
        mapped: Final = cursor.position(index, right=right)
        return shifted_text_offset(mapped, escapes, right=right) if mapped is not None else None

    return position


def positions_at_end(original: str, visible: str, tokens: TokenMap, *, structured: bool) -> Position:
    @cache
    def build() -> Position:
        return completed_positions(original, visible, tokens, structured=structured)

    def position(index: int, *, right: bool) -> int | None:
        return build()(index, right=right)

    return position
