from collections.abc import Sequence
from dataclasses import replace
from itertools import chain
from typing import Final, TypeAlias

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts, stream_item_field
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    CodeStepGroups,
    CodeStepText,
    code_step_texts,
    with_code_step_texts,
)
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    code_step_groups as encrypted_code_step_groups,
)
from litellm.types.llms.openai import AllMessageValues


def code_step_groups(item: object) -> CodeStepGroups:
    if stream_item_field(item, "type") != "reasoning":
        return ()
    return encrypted_code_step_groups(stream_item_field(item, "encrypted_content"))


def scanned_code_step_texts(item: object) -> tuple[CodeStepText, ...]:
    return tuple(chain.from_iterable(texts for _, texts in code_step_groups(item)))


def _group_step_ids(groups: CodeStepGroups) -> tuple[str, ...]:
    return tuple(step_id for step_id, _ in groups)


def code_step_ids(input_items: Sequence[object]) -> frozenset[str]:
    return frozenset(chain.from_iterable(_group_step_ids(code_step_groups(item)) for item in input_items))


def _is_code_step_row(message: object, step_ids: frozenset[str]) -> bool:
    return stream_item_field(message, "role") == "tool" and stream_item_field(message, "tool_call_id") in step_ids


def without_code_step_rows(
    messages: Sequence[AllMessageValues], step_ids: frozenset[str]
) -> tuple[AllMessageValues, ...]:
    return tuple(message for message in messages if not _is_code_step_row(message, step_ids))


CodeStepRewrite: TypeAlias = tuple[str, CodeStepText]


def _item_code_texts(item: object) -> tuple[CodeStepRewrite, ...]:
    encrypted_content: Final = stream_item_field(item, "encrypted_content")
    if stream_item_field(item, "type") != "reasoning" or not isinstance(encrypted_content, str):
        return ()
    return tuple((encrypted_content, text) for text in code_step_texts(encrypted_content))


def code_step_row_rewrites(
    messages: Sequence[AllMessageValues], input_items: Sequence[object]
) -> tuple[CodeStepRewrite, ...] | None:
    """
    The texts a guardrail rewrote in the code step rows it handed back, each
    with the ``encrypted_content`` of the reasoning item that carries it, or
    ``None`` when the rows no longer line up with those texts. A step whose
    call and result sit in two items keeps a row per text of each.
    """
    expected: Final = tuple(chain.from_iterable(map(_item_code_texts, input_items)))
    step_ids: Final = frozenset(text.step_id for _, text in expected)
    returned: Final = tuple(message_slot_texts(message) for message in messages if _is_code_step_row(message, step_ids))
    if len(returned) != len(expected) or any(len(slots) != 1 for slots in returned):
        return None
    return tuple(
        (source, replace(text, text=slots[0]))
        for (source, text), slots in zip(expected, returned, strict=True)
        if slots[0] != text.text
    )


def with_code_step_rewrites(item: object, rewrites: Sequence[CodeStepRewrite]) -> object:
    fields: Final = as_str_mapping(item)
    encrypted_content: Final = None if fields is None else fields.get("encrypted_content")
    own: Final = tuple(text for source, text in rewrites if source == encrypted_content)
    if fields is None or not own or not isinstance(encrypted_content, str):
        return item
    return {**fields, "encrypted_content": with_code_step_texts(encrypted_content, own)}
