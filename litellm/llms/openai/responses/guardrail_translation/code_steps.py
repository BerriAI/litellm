from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import chain
from typing import Final, TypeAlias

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts, stream_item_field
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    CodeStepText,
    code_step_texts,
    with_code_step_texts,
)
from litellm.types.llms.openai import AllMessageValues, ChatCompletionTextObject, ChatCompletionToolMessage

CodeStepGroups: TypeAlias = tuple[tuple[str, tuple[CodeStepText, ...]], ...]


def code_step_groups(item: object) -> CodeStepGroups:
    if stream_item_field(item, "type") != "reasoning":
        return ()
    texts: Final = code_step_texts(stream_item_field(item, "encrypted_content"))
    step_ids: Final = tuple(dict.fromkeys(text.step_id for text in texts))
    return tuple((step_id, tuple(text for text in texts if text.step_id == step_id)) for step_id in step_ids)


def scanned_code_step_texts(item: object) -> tuple[CodeStepText, ...]:
    return tuple(chain.from_iterable(texts for _, texts in code_step_groups(item)))


def _code_step_row(step_id: str, texts: Sequence[CodeStepText]) -> AllMessageValues:
    return ChatCompletionToolMessage(
        role="tool",
        tool_call_id=step_id,
        content=[ChatCompletionTextObject(type="text", text=text.text) for text in texts],
    )


def _group_step_ids(groups: CodeStepGroups) -> tuple[str, ...]:
    return tuple(step_id for step_id, _ in groups)


def code_step_ids(input_items: Sequence[object]) -> frozenset[str]:
    return frozenset(chain.from_iterable(_group_step_ids(code_step_groups(item)) for item in input_items))


def with_code_step_rows(
    messages: Sequence[AllMessageValues],
    input_items: Sequence[object],
    messages_of: Callable[[Sequence[object]], Sequence[object]],
) -> tuple[AllMessageValues, ...]:
    """
    ``messages`` with a ``tool`` row per code step ahead of the messages of the
    reasoning item that carries it. ``messages_of`` converts input items the
    way ``messages`` was built, which places each item's rows.
    """
    rows_at: Final = tuple(
        (len(messages_of(input_items[:index])), tuple(_code_step_row(step_id, texts) for step_id, texts in groups))
        for index, item in enumerate(input_items)
        if (groups := code_step_groups(item))
    )
    if not rows_at:
        return tuple(messages)
    cuts: Final = (0, *(at for at, _ in rows_at), len(messages))
    return tuple(
        chain.from_iterable(
            (*messages[start:end], *(rows_at[index][1] if index < len(rows_at) else ()))
            for index, (start, end) in enumerate(zip(cuts, cuts[1:]))
        )
    )


def _is_code_step_row(message: object, step_ids: frozenset[str]) -> bool:
    return stream_item_field(message, "role") == "tool" and stream_item_field(message, "tool_call_id") in step_ids


def without_code_step_rows(
    messages: Sequence[AllMessageValues], step_ids: frozenset[str]
) -> tuple[AllMessageValues, ...]:
    return tuple(message for message in messages if not _is_code_step_row(message, step_ids))


def code_step_row_rewrites(
    messages: Sequence[AllMessageValues], input_items: Sequence[object]
) -> tuple[CodeStepText, ...] | None:
    """
    The texts a guardrail rewrote in the code step rows it handed back, or
    ``None`` when a row no longer lines up with the step's texts.
    """
    groups: Final = dict(chain.from_iterable(map(code_step_groups, input_items)))
    rows: Final = tuple(
        (texts, message_slot_texts(message))
        for message in messages
        if _is_code_step_row(message, frozenset(groups))
        and (texts := groups.get(str(stream_item_field(message, "tool_call_id")))) is not None
    )
    if any(len(texts) != len(returned) for texts, returned in rows):
        return None
    return tuple(chain.from_iterable(_rewritten_texts(texts, returned) for texts, returned in rows))


def _rewritten_texts(texts: Sequence[CodeStepText], returned: Sequence[str]) -> tuple[CodeStepText, ...]:
    return tuple(
        replace(text, text=returned_text)
        for text, returned_text in zip(texts, returned, strict=True)
        if returned_text != text.text
    )


def with_code_step_rewrites(item: object, rewrites: Sequence[CodeStepText]) -> object:
    fields: Final = as_str_mapping(item)
    encrypted_content: Final = None if fields is None else fields.get("encrypted_content")
    step_ids: Final = frozenset(_group_step_ids(code_step_groups(item)))
    own: Final = tuple(rewrite for rewrite in rewrites if rewrite.step_id in step_ids)
    if fields is None or not own or not isinstance(encrypted_content, str):
        return item
    return {**fields, "encrypted_content": with_code_step_texts(encrypted_content, own)}
