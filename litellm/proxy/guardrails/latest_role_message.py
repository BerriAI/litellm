"""Which flattened guardrail texts come from which request message, and from the latest human turn. No I/O."""

import functools
import itertools
from collections.abc import Collection, Mapping, Sequence
from typing import Final, TypeAlias

from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts, role_out_of_guardrail_scope
from litellm.llms.openai.responses.guardrail_translation.handler import (
    holds_tool_result,
    scannable_instructions,
    tool_output_texts,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import CallTypes


class _ResponsesContentPart(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str | None = None


class _ResponsesInputItem(LiteLLMBaseModel):
    """The slice of a raw Responses ``input`` item that decides which ``texts`` it flattens to."""

    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    role: str | None = None
    content: str | tuple[_ResponsesContentPart, ...] | None = None
    output: object = None
    call_id: object = None

    def text_count(self, *, skip_system: bool, skip_tool: bool) -> int:
        is_tool_output: Final = holds_tool_result(self)
        role: Final = "tool" if is_tool_output else (self.role or "").lower()
        if role_out_of_guardrail_scope(role, skip_system_message=skip_system, skip_tool_message=skip_tool):
            return 0
        if is_tool_output:
            return len(tool_output_texts(self))
        if isinstance(self.content, str):
            return 1
        if self.content is None:
            return 0
        return sum(part.text is not None for part in self.content)


_ResponsesInput: TypeAlias = str | tuple[_ResponsesInputItem, ...] | None
_RESPONSES_INPUT: Final[TypeAdapter[_ResponsesInput]] = TypeAdapter(_ResponsesInput)


def text_source_message_indices(texts: Sequence[str], messages: Sequence[AllMessageValues]) -> tuple[int, ...] | None:
    """Map every ``texts`` entry to the index of the structured message it was flattened from.

    A message's texts are consumed only when they sit at the running position of
    ``texts``; messages the translation handler added without a counterpart in
    ``texts`` (Responses ``function_call_output``, ``reasoning``) are skipped. The walk
    runs front-to-back and back-to-front and both must agree, so an added message whose
    text happens to equal a neighbouring real message's text cannot steal that text's
    attribution. Returns None otherwise.
    """
    runs: Final = tuple(message_slot_texts(message) for message in messages)

    def walk(ordered_runs: Sequence[tuple[str, ...]], ordered_texts: Sequence[str]) -> tuple[int, ...]:
        def consume(sources: tuple[int, ...], item: tuple[int, tuple[str, ...]]) -> tuple[int, ...]:
            position, run = item
            start: Final = len(sources)
            if run and tuple(ordered_texts[start : start + len(run)]) == run:
                return sources + (position,) * len(run)
            return sources

        return functools.reduce(consume, enumerate(ordered_runs), ())

    forward: Final = walk(runs, texts)
    last: Final = len(runs) - 1
    backward: Final = tuple(
        last - position for position in walk(tuple(run[::-1] for run in runs[::-1]), texts[::-1])[::-1]
    )
    return forward if len(forward) == len(texts) and forward == backward else None


def responses_reasoning_text_indices(
    texts: Sequence[str],
    request_data: Mapping[str, object],
    *,
    skip_system: bool,
    skip_tool: bool,
) -> frozenset[int] | None:
    """Return the ``texts`` indices flattened from Responses ``reasoning`` input items.

    The Responses translation handler gives those model-authored items the default
    ``user`` role, so the latest-turn selection must not mistake one for a human turn.
    Empty for requests without a Responses ``input`` item list; None when the raw items
    (after the leading ``instructions`` text, both minus whatever ``skip_system`` and ``skip_tool`` drop)
    do not account for every entry of ``texts``.
    """
    try:
        raw_input: Final = _RESPONSES_INPUT.validate_python(request_data.get("input"))
    except ValidationError:
        return None
    if not isinstance(raw_input, tuple):
        return frozenset()
    offset: Final = 0 if scannable_instructions(request_data, skip_system=skip_system) is None else 1
    counts: Final = tuple(item.text_count(skip_system=skip_system, skip_tool=skip_tool) for item in raw_input)
    if offset + sum(counts) != len(texts):
        return None
    starts: Final = itertools.accumulate(counts, initial=offset)
    return frozenset(
        text_idx
        for item, count, start in zip(raw_input, counts, starts)
        if item.type == "reasoning"
        for text_idx in range(start, start + count)
    )


_RESPONSES_CALL_TYPES: Final = frozenset((CallTypes.responses.value, CallTypes.aresponses.value))


def call_reasoning_text_indices(
    texts: Sequence[str],
    request_data: Mapping[str, object],
    call_type: str | None,
    *,
    skip_system: bool,
    skip_tool: bool,
) -> frozenset[int] | None:
    """Return the ``texts`` indices flattened from Responses ``reasoning`` items, read only on a Responses call.

    The request body cannot say which endpoint it came in on, so its ``input`` list counts
    only when ``call_type`` is a Responses call. Empty for any other call type; None, meaning
    the reasoning texts cannot be told apart, when ``call_type`` is unknown and the body
    carries an ``input`` list, or when that list does not account for every entry of ``texts``.
    """
    if call_type in _RESPONSES_CALL_TYPES:
        return responses_reasoning_text_indices(texts, request_data, skip_system=skip_system, skip_tool=skip_tool)
    if call_type is None and isinstance(request_data.get("input"), list):
        return None
    return frozenset()


def _without_content(message: Mapping[str, object]) -> bool:
    return not message.get("content")


def latest_role_text_indices(
    texts: Sequence[str],
    messages: Sequence[AllMessageValues],
    reasoning_texts: frozenset[int] | None,
    *,
    roles: Collection[str],
    skip_contentless: bool = False,
) -> frozenset[int] | None:
    """Return the ``texts`` indices of only the latest message whose role is one of ``roles``.

    With ``skip_contentless``, a message with no content at all, such as a Responses ``reasoning`` item
    that carries no text, is never that message.

    The latest message is chosen from ``messages`` itself, so a latest turn without text
    (image only) yields an empty set rather than promoting an earlier turn. Messages
    holding a ``reasoning_texts`` index, which come from Responses ``reasoning`` items,
    are never that turn. Returns None when ``reasoning_texts`` is None, ``texts`` cannot be
    aligned with ``messages``, no such message exists, or the latest one carries text that
    never reached ``texts``.
    """
    sources: Final = text_source_message_indices(texts, messages)
    if sources is None or reasoning_texts is None:
        return None
    reasoning_messages: Final = frozenset(sources[text_idx] for text_idx in reasoning_texts)
    latest: Final = max(
        (
            idx
            for idx, message in enumerate(messages)
            if idx not in reasoning_messages
            and message.get("role") in roles
            and not (skip_contentless and _without_content(message))
        ),
        default=None,
    )
    if latest is None:
        return None
    if latest not in sources and message_slot_texts(messages[latest]):
        return None
    return frozenset(text_idx for text_idx, source in enumerate(sources) if source == latest)
