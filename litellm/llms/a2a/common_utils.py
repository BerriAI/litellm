"""
Common utilities for A2A (Agent-to-Agent) Protocol
"""

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Final

from pydantic import BaseModel

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, decoded_json_object, iter_items
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_content_list_to_str,
)
from litellm.llms.azure_ai.common_utils import has_azure_entra_params, resolve_azure_ai_agent_auth_header
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.openai import AllMessageValues


class A2AError(BaseLLMException):
    """Base exception for A2A protocol errors"""

    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict[str, str] = {},
    ):
        super().__init__(
            status_code=status_code,
            message=message,
            headers=headers,
        )


A2A_V1_STREAM_ENVELOPE_KEYS: Final = frozenset({"message", "task", "statusUpdate", "artifactUpdate"})


def serialize_a2a_data_part(data: object) -> str:
    try:
        return json.dumps(data, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(data)


def is_a2a_text_part(part: Mapping[str, object]) -> bool:
    if "kind" in part:
        return part["kind"] == "text"
    return isinstance(part.get("text"), str)


def unwrap_a2a_v1_envelope(result: Mapping[str, object]) -> tuple[tuple[str, ...], Mapping[str, object]]:
    envelope_key: Final = (
        None if "kind" in result else next((key for key in result if key in A2A_V1_STREAM_ENVELOPE_KEYS), None)
    )
    body: Final = None if envelope_key is None else as_str_mapping(result[envelope_key])
    if envelope_key is None or body is None:
        return (), result
    return (envelope_key,), body


def _message_role(message: Mapping[str, object]) -> object:
    return message.get("role", "user")


def convert_messages_to_prompt(messages: list[AllMessageValues]) -> str:
    """
    Convert OpenAI messages to a single prompt string for A2A agent.

    Formats each message as "{role}: {content}" and joins with newlines
    to preserve conversation history. Handles both string and list content.

    Args:
        messages: List of OpenAI-format messages

    Returns:
        Formatted prompt string with full conversation context
    """
    conversation_parts: Final[list[str]] = []
    for msg in messages:
        # Use LiteLLM's helper to extract text from content (handles both str and list)
        content_text = convert_content_list_to_str(message=msg)

        # Get role
        if isinstance(msg, BaseModel):
            role = _message_role(msg.model_dump())
        elif isinstance(msg, dict):
            role = msg.get("role", "user")
        else:
            role = dict(msg).get("role", "user")

        if content_text:
            conversation_parts.append(f"{role}: {content_text}")

    return "\n".join(conversation_parts)


def _join_with_spaces(texts: Sequence[object]) -> str:
    strings: Final = [text for text in texts if isinstance(text, str)]
    if len(strings) == len(texts):
        return " ".join(strings)
    first_bad: Final = next(position for position, text in enumerate(texts) if not isinstance(text, str))
    raise TypeError(f"sequence item {first_bad}: expected str instance, {type(texts[first_bad]).__name__} found")


def extract_text_from_a2a_message(
    message: object, depth: int = 0, max_depth: int = 10, *, include_data: bool = True
) -> str:
    """
    Extract text content from A2A message parts.

    Args:
        message: A2A message dict with 'parts' containing text parts
        depth: Current recursion depth (internal use)
        include_data: Serialize legacy data parts unless the message uses a v1 envelope.
        max_depth: Maximum recursion depth to prevent infinite loops

    Returns:
        Concatenated text from all text parts
    """
    if message is None or depth >= max_depth:
        return ""

    parts: Final = iter_items(decoded_json_object(message).get("parts", []))
    text_parts: Final[list[object]] = []

    for part in parts:
        part_fields = decoded_json_object(part)
        if is_a2a_text_part(part_fields):
            text_parts.append(part_fields.get("text", ""))
        elif include_data and part_fields.get("kind") == "data" and part_fields.get("data") is not None:
            text_parts.append(serialize_a2a_data_part(part_fields["data"]))
        # Handle nested parts if they exist
        elif "parts" in part_fields:
            nested_text = extract_text_from_a2a_message(part_fields, depth + 1, max_depth, include_data=include_data)
            if nested_text:
                text_parts.append(nested_text)

    return _join_with_spaces(text_parts)


def extract_text_from_a2a_response(response_dict: Mapping[str, object], max_depth: int = 10) -> str:
    """
    Extract text content from A2A response result.

    Args:
        response_dict: A2A response dict with 'result' containing message
        max_depth: Maximum recursion depth to prevent infinite loops

    Returns:
        Text from response message parts
    """
    raw_result: Final = as_str_mapping(response_dict.get("result"))
    if raw_result is None:
        return ""
    prefix, result = unwrap_a2a_v1_envelope(raw_result)
    include_data: Final = not prefix or "kind" in result

    # A2A response can have different formats:
    # 1. Direct message: {"result": {"kind": "message", "parts": [...]}}
    # 2. Nested message: {"result": {"message": {"parts": [...]}}}
    # 3. Task with artifacts: {"result": {"kind": "task", "artifacts": [{"parts": [...]}]}}
    # 4. Task with status message: {"result": {"kind": "task", "status": {"message": {"parts": [...]}}}}
    # 5. Streaming artifact-update: {"result": {"kind": "artifact-update", "artifact": {"parts": [...]}}}

    # Check if result itself has parts (direct message)
    if "parts" in result:
        return extract_text_from_a2a_message(result, depth=0, max_depth=max_depth, include_data=include_data)

    # Check for nested message
    message: Final = result.get("message")
    if message:
        return extract_text_from_a2a_message(message, depth=0, max_depth=max_depth, include_data=include_data)

    # Check for streaming artifact-update (singular artifact)
    artifact: Final = result.get("artifact")
    if artifact and isinstance(artifact, dict):
        return extract_text_from_a2a_message(artifact, depth=0, max_depth=max_depth, include_data=include_data)

    # Check for task status message (common in Gemini A2A agents)
    status: Final = result.get("status", {})
    if isinstance(status, dict):
        status_message: Final = status.get("message")
        if status_message:
            return extract_text_from_a2a_message(
                status_message, depth=0, max_depth=max_depth, include_data=include_data
            )

    # Handle task result with artifacts (plural, array)
    artifacts: Final = as_object_list(result.get("artifacts"))
    if artifacts:
        return extract_text_from_a2a_message(artifacts[0], depth=0, max_depth=max_depth, include_data=include_data)

    return ""


AgentAuthHeaderResolver = Callable[[Mapping[str, object]], Awaitable[Mapping[str, str]]]


def a2a_hop_uses_entra(litellm_params: Mapping[str, object], custom_llm_provider: object) -> bool:
    return not custom_llm_provider and has_azure_entra_params(litellm_params)


async def resolve_a2a_hop_auth_header(
    litellm_params: Mapping[str, object],
    custom_llm_provider: object,
    resolve_entra_header: AgentAuthHeaderResolver = resolve_azure_ai_agent_auth_header,
    agent_extra_headers: Mapping[str, str] | None = None,
) -> Mapping[str, str] | None:
    if a2a_hop_uses_entra(litellm_params, custom_llm_provider):
        return await resolve_entra_header(litellm_params)
    if custom_llm_provider or any(name.lower() == "authorization" for name in (agent_extra_headers or {})):
        return None
    api_key: Final = litellm_params.get("api_key")
    return {"Authorization": f"Bearer {api_key}"} if isinstance(api_key, str) and api_key else None
