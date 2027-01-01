"""Codex CLI wire-format quirks shared by the Responses API providers that need them.

Codex sends history item types that api.openai.com accepts but other Responses
backends reject with ``400 Invalid 'input': value did not match any expected
variant``. Both Amazon Bedrock endpoints reject them:

- ``bedrock-mantle.{region}.api.aws`` (verified against ``openai.gpt-5.6-sol``)
- ``bedrock-runtime.{region}.amazonaws.com/openai/v1`` (same, verified separately)

They are *history* items, so they only appear from the second turn of a session
onward -- a first-turn request succeeds and hides the problem entirely.

An ``agent_message`` content block's ``encrypted_content`` is ciphertext that only the
backend that issued it can decrypt for the recipient model. A backend that declares
``supports_encrypted_agent_messages`` gets those items intact, since turning them into
text would hand the model ciphertext it believes it wrote.

Codex also sends a ``web_search`` tool on every turn. api.openai.com runs that tool
itself; a backend with no server-side tools rejects the whole request over it, so
the same providers drop the tool types their backend does not accept.

Over a Responses WebSocket, Codex marks each turn of a Responses-Lite catalog model
with a ``ws_request_header_x_openai_internal_codex_responses_lite`` entry in
``client_metadata``. OpenAI and Azure read it, in any letter case, as that turn's request
header, and a model that does not take Responses-Lite refuses the turn.

Both helpers are pure transforms that report what they rewrote or dropped; callers
do their own logging, so each provider keeps its own wording.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Final

from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.llms.openai import ResponseInputParam

AGENT_MESSAGE_INPUT_ITEM_TYPE: Final = "agent_message"
CONTEXT_COMPACTION_INPUT_ITEM_TYPE: Final = "context_compaction"
LOCAL_SHELL_CALL_INPUT_ITEM_TYPE: Final = "local_shell_call"
_CIPHERTEXT: Final = re.compile(r"[A-Za-z0-9+/_-]{64,}={0,2}")
_CODEX_RESPONSES_LITE_METADATA_KEY: Final = "ws_request_header_x_openai_internal_codex_responses_lite"


def is_codex_responses_lite_metadata_key(key: str) -> bool:
    return key.lower() == _CODEX_RESPONSES_LITE_METADATA_KEY


class _RewrittenOutputTextBlock(TypedDict):
    type: ReadOnly[str]
    text: ReadOnly[str]


class _RewrittenAssistantMessageItem(TypedDict):
    type: ReadOnly[str]
    role: ReadOnly[str]
    content: ReadOnly[tuple[_RewrittenOutputTextBlock, ...]]


class _RewrittenCompactionItem(TypedDict):
    type: ReadOnly[str]
    encrypted_content: ReadOnly[str]


class _RewrittenFunctionCallItem(TypedDict):
    type: ReadOnly[str]
    call_id: ReadOnly[str]
    name: ReadOnly[str]
    arguments: ReadOnly[str]


def _json_object(value: object) -> "Mapping[str, object] | None":
    return value if isinstance(value, dict) else None


def _agent_message_text(item: "Mapping[str, object]") -> str:
    content: Final = as_object_list(item.get("content"))
    if content is None:
        return ""
    return "".join(
        str(block.get("text") or block.get("encrypted_content") or "")
        for block in map(_json_object, content)
        if block is not None
    )


def _is_encrypted_block(block: object) -> bool:
    mapping: Final = as_str_mapping(block)
    return mapping is not None and bool(mapping.get("encrypted_content"))


def _carries_encrypted_content(item: "Mapping[str, object]") -> bool:
    return any(_is_encrypted_block(block) for block in as_object_list(item.get("content")) or ())


def _is_ciphertext_block(block: object) -> bool:
    mapping: Final = as_str_mapping(block)
    payload: Final = mapping.get("encrypted_content") if mapping is not None else None
    return isinstance(payload, str) and _CIPHERTEXT.fullmatch(payload.strip()) is not None


def _normalize_agent_message_item(item: "Mapping[str, object]") -> "_RewrittenAssistantMessageItem | None":
    text: Final = _agent_message_text(item)
    if not text:
        return None
    rewritten: Final[_RewrittenAssistantMessageItem] = {
        "type": "message",
        "role": "assistant",
        "content": ({"type": "output_text", "text": text},),
    }
    return rewritten


def _normalize_context_compaction_item(item: "Mapping[str, object]") -> "_RewrittenCompactionItem | None":
    encrypted_content: Final = item.get("encrypted_content")
    if not isinstance(encrypted_content, str) or not encrypted_content:
        return None
    rewritten: Final[_RewrittenCompactionItem] = {"type": "compaction", "encrypted_content": encrypted_content}
    return rewritten


def _normalize_local_shell_call_item(item: "Mapping[str, object]") -> "_RewrittenFunctionCallItem | None":
    call_id: Final = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        return None
    action: Final = item.get("action")
    rewritten: Final[_RewrittenFunctionCallItem] = {
        "type": "function_call",
        "call_id": call_id,
        "name": "local_shell",
        "arguments": json.dumps(action) if isinstance(action, dict) else "{}",
    }
    return rewritten


def _normalize_input_item(item: object, keep_encrypted_agent_messages: bool) -> "tuple[object, str | None]":
    """Returns (normalized item, or None to drop it; original type when rewritten)."""
    mapping: Final = as_str_mapping(item)
    if mapping is None:
        return item, None
    item_type: Final = mapping.get("type")
    if item_type == AGENT_MESSAGE_INPUT_ITEM_TYPE:
        if keep_encrypted_agent_messages and _carries_encrypted_content(mapping):
            return item, None
        return _normalize_agent_message_item(mapping), AGENT_MESSAGE_INPUT_ITEM_TYPE
    if item_type == CONTEXT_COMPACTION_INPUT_ITEM_TYPE:
        return _normalize_context_compaction_item(mapping), CONTEXT_COMPACTION_INPUT_ITEM_TYPE
    if item_type == LOCAL_SHELL_CALL_INPUT_ITEM_TYPE:
        return _normalize_local_shell_call_item(mapping), LOCAL_SHELL_CALL_INPUT_ITEM_TYPE
    return item, None


def has_encrypted_agent_messages(input: "str | ResponseInputParam") -> bool:
    """Whether an ``agent_message`` item carries ciphertext. Codex also puts readable text in the
    ``encrypted_content`` slot when the backend did not encrypt it, so only one long unbroken base64
    token counts."""
    if not isinstance(input, list):
        return False
    return any(
        (m := as_str_mapping(item)) is not None
        and m.get("type") == AGENT_MESSAGE_INPUT_ITEM_TYPE
        and any(_is_ciphertext_block(block) for block in as_object_list(m.get("content")) or ())
        for item in input
    )


def normalize_codex_input_items(
    input: "str | ResponseInputParam",
    *,
    keep_encrypted_agent_messages: bool,
) -> "tuple[str | ResponseInputParam, tuple[str, ...]]":
    """Rewrite the Codex history item types a Responses backend rejects.

    ``agent_message`` (Codex multi-agent traffic) carrying an ``encrypted_content``
    block is forwarded intact when ``keep_encrypted_agent_messages`` is set, because
    only the backend can read it. Otherwise it becomes an assistant message: a backend
    that never encrypts gets the plaintext payload Codex puts in that slot when the
    model issued no encrypted args. ``context_compaction`` becomes the ``compaction``
    spelling these backends accept, and ``local_shell_call`` becomes the
    ``function_call`` its recorded ``function_call_output`` already pairs with.

    Returns the normalized input and the sorted set of types that were rewritten,
    so the caller can log in its own words. Non-list input is returned untouched.
    """
    if not isinstance(input, list):
        return input, ()
    normalized: Final = tuple(_normalize_input_item(item, keep_encrypted_agent_messages) for item in input)
    rewritten_types: Final = tuple(sorted(frozenset(item_type for _, item_type in normalized if item_type is not None)))
    kept: Final = [i for i, _ in normalized if i is not None]
    # Codex passthrough items sit outside the OpenAI input union.
    return kept, rewritten_types  # pyright: ignore[reportReturnType]  # see above


def convert_agent_messages_or_refuse(
    input: "str | ResponseInputParam", *, model: str, provider: str
) -> "str | ResponseInputParam":
    """The input for a deployment that set ``convert_agent_messages``, or a 400 when an ``agent_message`` is
    encrypted, since its backend cannot read the ciphertext."""
    if has_encrypted_agent_messages(input):
        raise BadRequestError(
            message=(
                "convert_agent_messages=True: input contains an agent_message item with encrypted_content that "
                f"cannot be forwarded to {provider}. Only plain-text agent_message items can be converted. Remove "
                "the encrypted item or route this request to a backend that natively supports the multi-agent "
                "Responses API."
            ),
            model=model,
            llm_provider=provider,
        )
    converted, rewritten_types = normalize_codex_input_items(input, keep_encrypted_agent_messages=False)
    if rewritten_types:
        verbose_logger.info(
            "%s: converted Responses API input item type(s) %s to standard messages.", provider, rewritten_types
        )
    return converted


def drop_unsupported_tools(
    tools: "Sequence[object]", supported_types: "frozenset[str]"
) -> "tuple[tuple[object, ...], tuple[str, ...]]":
    """Keep the tools whose ``type`` the backend accepts; non-dict tools pass through.

    Returns the kept tools and the sorted set of dropped types.
    """
    kept: Final = tuple(
        tool
        for tool in tools
        if (tool_object := _json_object(tool)) is None or tool_object.get("type") in supported_types
    )
    dropped_types: Final = tuple(
        sorted(
            frozenset(
                str(tool_object.get("type"))
                for tool_object in map(_json_object, tools)
                if tool_object is not None and tool_object.get("type") not in supported_types
            )
        )
    )
    return kept, dropped_types
