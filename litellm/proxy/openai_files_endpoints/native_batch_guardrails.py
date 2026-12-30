"""
Project provider-native batch rows into standard chat messages for pre-call guardrails,
and write guardrail redactions back into the native payload in place.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

from typing_extensions import assert_never

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.llms.bedrock import BedrockNativeBatchInputFamily
from litellm.types.utils import CallTypes, CallTypesLiteral

_ALLOWED_TEXT_BLOCK_KEYS: Final = frozenset({"type", "text", "cache_control", "cachePoint"})
_BENIGN_METADATA_BLOCK_KEYS: Final = frozenset({"cachePoint", "cache_control"})
_FAMILY_PRIMARY_KEYS: Final = frozenset({"messages", "prompt", "inputText", "texts"})
_MESSAGES_ALLOWED_TOP_LEVEL_KEYS: Final = frozenset(
    {
        "messages",
        "system",
        "anthropic_version",
        "anthropic_beta",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop_sequences",
        "thinking",
        "metadata",
        "output_config",
        "inferenceConfig",
        "schemaVersion",
        "performanceConfig",
    }
)
_ALLOWED_OUTPUT_CONFIG_EFFORTS: Final = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})
_PROMPT_ALLOWED_TOP_LEVEL_KEYS: Final = frozenset(
    {
        "prompt",
        "max_gen_len",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop",
        "stop_sequences",
    }
)
_INPUT_TEXT_ALLOWED_TOP_LEVEL_KEYS: Final = frozenset(
    {
        "inputText",
        "textGenerationConfig",
        "dimensions",
        "normalize",
        "embeddingTypes",
    }
)
_COHERE_TEXTS_ALLOWED_TOP_LEVEL_KEYS: Final = frozenset(
    {
        "texts",
        "input_type",
        "truncate",
        "embedding_types",
        "output_dimension",
    }
)


class _MetadataOnlyBlock:
    """Sentinel for metadata-only blocks (e.g. cachePoint) that carry no user text."""


_SKIP_BLOCK: Final = _MetadataOnlyBlock()


@dataclass(frozen=True, slots=True)
class _TopLevelStringSlot:
    key: str


@dataclass(frozen=True, slots=True)
class _SystemBlockSlot:
    index: int


@dataclass(frozen=True, slots=True)
class _MessageContentSlot:
    message_index: int


@dataclass(frozen=True, slots=True)
class _MessageBlockSlot:
    message_index: int
    block_index: int


@dataclass(frozen=True, slots=True)
class _ListStringSlot:
    key: str
    index: int


_NativeTextSlot: TypeAlias = (
    _TopLevelStringSlot | _SystemBlockSlot | _MessageContentSlot | _MessageBlockSlot | _ListStringSlot
)


def _replace_list_item(items: Sequence[object], index: int, value: object) -> Sequence[object]:
    return [*items[:index], value, *items[index + 1 :]]


def _apply_slot_redaction(
    current: Mapping[str, object], slot: _NativeTextSlot, new_text: str
) -> Mapping[str, object] | None:
    match slot:
        case _TopLevelStringSlot(key=key):
            return {**current, key: new_text}
        case _SystemBlockSlot(index=index):
            system_list: Final = as_object_list(current.get("system"))
            if system_list is None or index >= len(system_list):
                return None
            block: Final = as_str_mapping(system_list[index])
            if block is None:
                return None
            return {**current, "system": _replace_list_item(system_list, index, {**block, "text": new_text})}
        case _MessageContentSlot(message_index=message_index):
            messages_list: Final = as_object_list(current.get("messages"))
            if messages_list is None or message_index >= len(messages_list):
                return None
            turn: Final = as_str_mapping(messages_list[message_index])
            if turn is None:
                return None
            return {
                **current,
                "messages": _replace_list_item(messages_list, message_index, {**turn, "content": new_text}),
            }
        case _MessageBlockSlot(message_index=message_index, block_index=block_index):
            messages_list_b: Final = as_object_list(current.get("messages"))
            if messages_list_b is None or message_index >= len(messages_list_b):
                return None
            turn_map: Final = as_str_mapping(messages_list_b[message_index])
            content_list: Final = as_object_list(turn_map.get("content")) if turn_map is not None else None
            if turn_map is None or content_list is None or block_index >= len(content_list):
                return None
            content_block: Final = as_str_mapping(content_list[block_index])
            if content_block is None:
                return None
            updated_blocks: Final = _replace_list_item(content_list, block_index, {**content_block, "text": new_text})
            return {
                **current,
                "messages": _replace_list_item(messages_list_b, message_index, {**turn_map, "content": updated_blocks}),
            }
        case _ListStringSlot(key=key, index=index):
            items_list: Final = as_object_list(current.get(key))
            if items_list is None or index >= len(items_list):
                return None
            return {**current, key: _replace_list_item(items_list, index, new_text)}
        case _:
            assert_never(slot)


def _extract_scanned_content(item: object) -> str | None:
    item_map: Final = as_str_mapping(item)
    if item_map is None:
        return None
    content: Final = item_map.get("content")
    return content if isinstance(content, str) else None


@dataclass(frozen=True, slots=True)
class NativeScanProjection:
    """
    Reversible mapping from a native Bedrock ``modelInput`` dict to a standard
    chat-completions body for pre-call guardrail scanning.
    """

    family: BedrockNativeBatchInputFamily
    call_type: CallTypesLiteral
    messages: tuple[Mapping[str, str], ...]
    slots: tuple[_NativeTextSlot, ...]

    def scan_body(self) -> Mapping[str, object]:
        return {"messages": [dict(message) for message in self.messages]}

    def apply_redactions(
        self,
        scanned_body: Mapping[str, object],
        original_model_input: Mapping[str, object],
    ) -> Mapping[str, object] | None:
        """
        Write redacted message strings back into a copy of ``original_model_input``.
        Returns None if the guardrail altered the message count or produced non-string content,
        so callers fail closed instead of dropping redactions.
        """
        scanned_messages: Final = as_object_list(scanned_body.get("messages"))
        if scanned_messages is None or len(scanned_messages) != len(self.slots):
            return None

        extracted: Final = tuple(_extract_scanned_content(item) for item in scanned_messages)
        if any(text is None for text in extracted):
            return None

        rewritten: Mapping[str, object] | None = original_model_input  # rebind-ok: fold redactions over slots
        for slot, new_text in zip(self.slots, extracted, strict=True):
            if rewritten is None or new_text is None:
                return None
            rewritten = _apply_slot_redaction(rewritten, slot, new_text)
        return rewritten


def _extract_text_block(block: object) -> _MetadataOnlyBlock | str | None:
    """
    Extract text from a Bedrock content block (Anthropic Messages or Converse/Nova).

    Returns:
      - ``str`` for a readable text block
      - ``_SKIP_BLOCK`` for a benign metadata-only block (e.g. ``{"cachePoint": ...}``)
      - ``None`` for any non-text or unknown block (fail closed)
    """
    fields: Final = as_str_mapping(block)
    if fields is None or not fields:
        return None
    if fields.keys() <= _BENIGN_METADATA_BLOCK_KEYS:
        return _SKIP_BLOCK
    if fields.keys() - _ALLOWED_TEXT_BLOCK_KEYS:
        return None
    block_type: Final = fields.get("type", "text")
    if block_type != "text":
        return None
    text: Final = fields.get("text")
    return text if isinstance(text, str) else None


def _project_system_field(
    system: object,
) -> tuple[tuple[Mapping[str, str], ...], tuple[_NativeTextSlot, ...]] | None:
    if system is None:
        return ((), ())
    if isinstance(system, str):
        return (({"role": "system", "content": system},), (_TopLevelStringSlot(key="system"),))
    system_blocks: Final = as_object_list(system)
    if not system_blocks:
        return None
    pairs: Final = tuple((idx, _extract_text_block(block)) for idx, block in enumerate(system_blocks))
    if any(text is None for _, text in pairs):
        return None
    messages: Final = tuple({"role": "system", "content": text} for _, text in pairs if isinstance(text, str))
    slots: Final = tuple(_SystemBlockSlot(index=idx) for idx, text in pairs if isinstance(text, str))
    return (messages, slots)


def _project_message_turn(
    msg_idx: int, raw_turn: object
) -> tuple[tuple[Mapping[str, str], ...], tuple[_NativeTextSlot, ...]] | None:
    turn: Final = as_str_mapping(raw_turn)
    if turn is None or turn.keys() - {"role", "content"}:
        return None
    role: Final = turn.get("role")
    if not isinstance(role, str) or not role:
        return None
    content: Final = turn.get("content")
    if isinstance(content, str):
        return (({"role": role, "content": content},), (_MessageContentSlot(message_index=msg_idx),))
    blocks: Final = as_object_list(content)
    if not blocks:
        return None
    pairs: Final = tuple((block_idx, _extract_text_block(block)) for block_idx, block in enumerate(blocks))
    if any(text is None for _, text in pairs):
        return None
    messages: Final = tuple({"role": role, "content": text} for _, text in pairs if isinstance(text, str))
    slots: Final = tuple(
        _MessageBlockSlot(message_index=msg_idx, block_index=block_idx)
        for block_idx, text in pairs
        if isinstance(text, str)
    )
    return (messages, slots)


def _is_safe_output_config(value: object) -> bool:
    config: Final = as_str_mapping(value)
    if config is None or config.keys() - {"effort"}:
        return False
    if "effort" not in config:
        return True
    effort: Final = config["effort"]
    return isinstance(effort, str) and effort in _ALLOWED_OUTPUT_CONFIG_EFFORTS


def _project_messages_family(model_input: Mapping[str, object]) -> NativeScanProjection | None:
    if "output_config" in model_input and not _is_safe_output_config(model_input["output_config"]):
        return None
    raw_messages: Final = as_object_list(model_input.get("messages"))
    if not raw_messages:
        return None

    system_part: Final = _project_system_field(model_input.get("system"))
    if system_part is None:
        return None

    turn_parts: Final = tuple(_project_message_turn(idx, raw_turn) for idx, raw_turn in enumerate(raw_messages))
    if any(part is None for part in turn_parts):
        return None

    valid_turns: Final = tuple(part for part in turn_parts if part is not None)
    all_messages: Final = (
        *system_part[0],
        *itertools.chain.from_iterable(part[0] for part in valid_turns),
    )
    all_slots: Final = (
        *system_part[1],
        *itertools.chain.from_iterable(part[1] for part in valid_turns),
    )
    if not all_messages:
        return None
    return NativeScanProjection(
        family=BedrockNativeBatchInputFamily.MESSAGES,
        call_type=CallTypes.acompletion.value,
        messages=all_messages,
        slots=all_slots,
    )


def _project_top_level_string(
    model_input: Mapping[str, object],
    *,
    key: str,
    family: BedrockNativeBatchInputFamily,
) -> NativeScanProjection | None:
    value: Final = model_input.get(key)
    if not isinstance(value, str) or not value:
        return None
    return NativeScanProjection(
        family=family,
        call_type=CallTypes.acompletion.value,
        messages=({"role": "user", "content": value},),
        slots=(_TopLevelStringSlot(key=key),),
    )


def _project_cohere_texts(model_input: Mapping[str, object]) -> NativeScanProjection | None:
    raw_texts: Final = as_object_list(model_input.get("texts"))
    if not raw_texts or not all(isinstance(item, str) for item in raw_texts):
        return None
    messages: Final = tuple({"role": "user", "content": item} for item in raw_texts if isinstance(item, str))
    slots: Final = tuple(_ListStringSlot(key="texts", index=idx) for idx in range(len(raw_texts)))
    return NativeScanProjection(
        family=BedrockNativeBatchInputFamily.COHERE_TEXTS,
        call_type=CallTypes.acompletion.value,
        messages=messages,
        slots=slots,
    )


def project_bedrock_model_input(model_input: Mapping[str, object]) -> NativeScanProjection | None:
    """
    Map a native Bedrock ``modelInput`` object to standard chat ``messages`` for pre-call
    guardrail scanning. Returns ``None`` (fail closed) unless exactly one supported family
    is present and every top-level key is in that family's allowlist, so unprojected
    content-bearing fields (such as ``tools``, ``toolConfig``, or
    ``additionalModelRequestFields``) can never bypass scanning.
    """
    matched_families: Final = model_input.keys() & _FAMILY_PRIMARY_KEYS
    if len(matched_families) != 1:
        return None
    if "messages" in matched_families:
        if model_input.keys() - _MESSAGES_ALLOWED_TOP_LEVEL_KEYS:
            return None
        return _project_messages_family(model_input)
    if "prompt" in matched_families:
        if model_input.keys() - _PROMPT_ALLOWED_TOP_LEVEL_KEYS:
            return None
        return _project_top_level_string(model_input, key="prompt", family=BedrockNativeBatchInputFamily.PROMPT)
    if "inputText" in matched_families:
        if model_input.keys() - _INPUT_TEXT_ALLOWED_TOP_LEVEL_KEYS:
            return None
        return _project_top_level_string(model_input, key="inputText", family=BedrockNativeBatchInputFamily.INPUT_TEXT)
    if "texts" in matched_families:
        if model_input.keys() - _COHERE_TEXTS_ALLOWED_TOP_LEVEL_KEYS:
            return None
        return _project_cohere_texts(model_input)
    return None
