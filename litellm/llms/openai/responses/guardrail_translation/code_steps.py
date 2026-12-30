from collections.abc import Sequence
from dataclasses import replace
from itertools import chain
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts, stream_item_field
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    CodeStepGroups,
    CodeStepText,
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


def code_step_row_rewrites(
    messages: Sequence[AllMessageValues], input_items: Sequence[object]
) -> tuple[CodeStepText, ...] | None:
    """
    The texts a guardrail rewrote in the code step rows it handed back, or
    ``None`` when a row no longer lines up with the step's texts.
    """
    groups: Final = dict(chain.from_iterable(map(code_step_groups, input_items)))
    rows: Final = tuple(
        (str(stream_item_field(message, "tool_call_id")), message_slot_texts(message))
        for message in messages
        if _is_code_step_row(message, frozenset(groups))
    )
    returned: Final = {step_id: _step_slots(rows, step_id) for step_id in dict.fromkeys(step_id for step_id, _ in rows)}
    if any(len(groups[step_id]) != len(slots) for step_id, slots in returned.items()):
        return None
    return tuple(chain.from_iterable(_rewritten_texts(groups[step_id], slots) for step_id, slots in returned.items()))


def _step_slots(rows: Sequence[tuple[str, tuple[str, ...]]], step_id: str) -> tuple[str, ...]:
    return tuple(chain.from_iterable(slots for row_step_id, slots in rows if row_step_id == step_id))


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
