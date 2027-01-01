"""
The chat messages a stored prompt renders, put back into the request shape of /v1/chat/completions, /v1/messages,
and /v1/completions, so the proxy can render the template before its pre-call guardrails scan the request.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.litellm_core_utils.prompt_templates.common_utils import convert_content_list_to_str
from litellm.llms.openai.completion.utils import transform_prompt
from litellm.types.llms.openai import AllMessageValues, ChatCompletionUserMessage

_SYSTEM_ROLES: Final = frozenset(("system", "developer"))


def text_completion_messages(prompt: object) -> tuple[AllMessageValues, ...] | None:
    """The user turns `text_completion` builds from a text prompt, or None for a token prompt."""
    if isinstance(prompt, str):
        return (ChatCompletionUserMessage(role="user", content=prompt),)
    entries: Final = as_object_list(prompt) or ()
    texts: Final = tuple(entry for entry in entries if isinstance(entry, str))
    if not texts or len(texts) != len(entries):
        return None
    return tuple(ChatCompletionUserMessage(role="user", content=text) for text in texts)


def _is_system(message: Mapping[str, object]) -> bool:
    return message.get("role") in _SYSTEM_ROLES


def _system_blocks(system: object) -> Sequence[object]:
    if isinstance(system, str):
        return ({"type": "text", "text": system},) if system else ()
    return as_object_list(system) or ()


def _anthropic_messages_fields(rendered: Sequence[AllMessageValues], system: object) -> Mapping[str, object]:
    turns: Final = [message for message in rendered if not _is_system(message)]
    template_system: Final = tuple(convert_content_list_to_str(message) for message in rendered if _is_system(message))
    template_blocks: Final = tuple({"type": "text", "text": text} for text in template_system if text)
    if not template_blocks:
        return MappingProxyType({"messages": turns})
    return MappingProxyType({"messages": turns, "system": [*template_blocks, *_system_blocks(system)]})


def rendered_request_fields(
    call_type: str, rendered: Sequence[AllMessageValues], system: object
) -> Mapping[str, object]:
    match call_type:
        case "atext_completion":
            return MappingProxyType({"prompt": transform_prompt(list(rendered))})
        case "anthropic_messages":
            return _anthropic_messages_fields(rendered, system)
        case _:
            return MappingProxyType({"messages": list(rendered)})
