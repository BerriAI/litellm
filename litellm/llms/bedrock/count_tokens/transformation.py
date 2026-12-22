"""
AWS Bedrock CountTokens API transformation logic.

This module handles the transformation of requests from Anthropic Messages API format
to AWS Bedrock's CountTokens API format and vice versa.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Final, Literal

from pydantic import JsonValue

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import (
    anthropic_message_objects,
    is_claude_model_target,
    json_message_without_provider_specific_fields,
    strip_unsigned_thinking_from_anthropic_messages,
    tools_without_custom_field,
)
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.common_utils import (
    get_bedrock_base_model,
    get_bedrock_cross_region_inference_regions,
    strip_bedrock_routing_prefix,
)

# Placeholder satisfying the Anthropic InvokeModel schema's required
# max_tokens field; CountTokens only counts input, so it has no effect
# on any generation.
DEFAULT_ANTHROPIC_INVOKE_MODEL_MAX_TOKENS: Final = 1024


def _json_dict(value: JsonValue) -> dict[str, JsonValue]:
    return value if isinstance(value, dict) else {}


def _json_list(value: JsonValue) -> list[JsonValue]:
    return value if isinstance(value, list) else []


def _to_converse_content(content: JsonValue) -> list[JsonValue]:
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        return content
    return []


def _to_converse_message(message: JsonValue) -> dict[str, JsonValue]:
    fields: Final = _json_dict(message)
    return {
        "role": fields.get("role"),
        "content": _to_converse_content(fields.get("content", "")),
    }


def _converse_message_problem(index: int, message: JsonValue) -> str | None:
    if not isinstance(message, dict):
        return f"Message {index} must be a dictionary"
    if "role" not in message:
        return f"Message {index} must have a 'role' field"
    if "content" not in message and "tool_calls" in message:
        return f"Message {index} has tool_calls and no content, which token counting cannot convert for this model"
    if "content" not in message:
        return f"Message {index} must have a 'content' field"
    return None


def count_tokens_messages_problem(messages: Sequence[JsonValue]) -> str | None:
    problems: Final = (_converse_message_problem(index, message) for index, message in enumerate(messages))
    return next((problem for problem in problems if problem is not None), None)


def _first_non_object(blocks: JsonValue) -> int | None:
    items: Final = blocks if isinstance(blocks, list) else []
    return next((position for position, block in enumerate(items) if not isinstance(block, dict)), None)


def _tool_result_content(block: Mapping[str, JsonValue]) -> JsonValue:
    if "type" not in block:
        return _json_dict(block.get("toolResult")).get("content")
    return block.get("content") if block.get("type") == "tool_result" else None


def _tool_result_block_problem(index: int, block_index: int, block: Mapping[str, JsonValue]) -> str | None:
    nested: Final = _first_non_object(_tool_result_content(block))
    if nested is None:
        return None
    return (
        f"Message {index} content block {block_index} is a tool result whose content block {nested} must be an object"
    )


def _block_problem(index: int, block_index: int, block: JsonValue) -> str | None:
    if not isinstance(block, dict):
        return f"Message {index} content block {block_index} must be an object"
    return _tool_result_block_problem(index, block_index, block)


def _content_block_problem(index: int, message: JsonValue) -> str | None:
    content: Final = _json_dict(message).get("content")
    blocks: Final = content if isinstance(content, list) else []
    problems: Final = (_block_problem(index, block_index, block) for block_index, block in enumerate(blocks))
    return next((problem for problem in problems if problem is not None), None)


def _system_block_problem(system: JsonValue) -> str | None:
    position: Final = _first_non_object(system)
    return None if position is None else f"System block {position} must be an object"


def _content_blocks_problem(messages: Sequence[JsonValue]) -> str | None:
    problems: Final = (_content_block_problem(index, message) for index, message in enumerate(messages))
    return next((problem for problem in problems if problem is not None), None)


def _inference_validates_anthropic_blocks(resolved_model: str, deployment_model: str) -> bool:
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    return (
        is_claude_model_target("bedrock", resolved_model)
        and BedrockModelInfo.get_bedrock_provider_config_for_messages_api(deployment_model) is not None
    )


def _sanitized_bedrock_tool_name(raw_name: JsonValue) -> str:
    name: Final = re.sub(r"[^a-zA-Z0-9_]", "_", raw_name if isinstance(raw_name, str) else "")
    prefixed: Final = name if not name or name[0].isalpha() else f"t_{name}"
    return prefixed[:64]


def _to_bedrock_tool_spec(tool: JsonValue) -> dict[str, JsonValue]:
    fields: Final = _json_dict(tool)
    chat_function: Final = _json_dict(fields.get("function"))
    spec: Final = chat_function or fields
    name: Final = _sanitized_bedrock_tool_name(spec.get("name", ""))
    schema_field: Final = "parameters" if chat_function else "input_schema"
    return {
        "toolSpec": {
            "name": name,
            "description": spec.get("description") or name,
            "inputSchema": {"json": spec.get(schema_field, {"type": "object", "properties": {}})},
        }
    }


class BedrockCountTokensConfig(BaseAWSLLM):
    """
    Configuration and transformation logic for AWS Bedrock CountTokens API.

    AWS Bedrock CountTokens API Specification:
    - Endpoint: POST /model/{modelId}/count-tokens
    - Input formats: 'invokeModel' or 'converse'
    - Response: {"inputTokens": <number>}
    """

    def _detect_input_type(self, request_data: Mapping[str, JsonValue]) -> Literal["converse", "invokeModel"]:
        """
        Detect whether to use 'converse' or 'invokeModel' input format.

        Args:
            request_data: The original request data

        Returns:
            'converse' or 'invokeModel'
        """
        messages: Final = request_data.get("messages")
        if isinstance(messages, list):
            # Anthropic content blocks carry a "type" key ({"type": "text", ...});
            # Converse blocks don't ({"text": ...}, {"toolUse": ...}). Converse
            # rejects Anthropic-shape blocks, so route those to invokeModel,
            # which forwards the body verbatim.
            for message in messages:
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, list) and any(isinstance(block, dict) and "type" in block for block in content):
                    return "invokeModel"
            return "converse"

        # For raw text or other formats, use invokeModel
        # This handles cases where the input is prompt-based or already in raw Bedrock format
        return "invokeModel"

    def transform_anthropic_to_bedrock_count_tokens(
        self,
        request_data: Mapping[str, JsonValue],
        model: str,
    ) -> dict[str, JsonValue]:
        """
        Transform request to Bedrock CountTokens format.
        Supports both Converse and InvokeModel input types.

        Input (Anthropic format):
        {
            "model": "claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hello!"}]
        }

        Output (Bedrock CountTokens format for Converse):
        {
            "input": {
                "converse": {
                    "messages": [...],
                    "system": [...] (if present)
                }
            }
        }

        Output (Bedrock CountTokens format for InvokeModel):
        {
            "input": {
                "invokeModel": {
                    "body": "<base64-encoded raw model input>"
                }
            }
        }
        """
        input_type: Final = self._detect_input_type(request_data)

        if input_type == "converse":
            return self._transform_to_converse_format(request_data)
        else:
            return self._transform_to_invoke_model_format(request_data, model)

    def _transform_to_converse_format(self, request_data: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """Transform to Converse input format, including system and tools."""
        messages: Final = _json_list(request_data.get("messages"))
        system: Final = request_data.get("system")
        tools: Final = request_data.get("tools")

        # Transform messages
        user_messages: Final[list[JsonValue]] = [_to_converse_message(message) for message in messages]

        converse_input: Final[dict[str, JsonValue]] = {"messages": user_messages}

        # Transform system prompt (string or list of blocks → Bedrock format)
        system_blocks: Final = self._transform_system(system)
        if system_blocks:
            converse_input["system"] = system_blocks

        # Transform tools (Anthropic format → Bedrock toolConfig)
        tool_config: Final = self._transform_tools(tools)
        if tool_config:
            converse_input["toolConfig"] = tool_config

        return {"input": {"converse": converse_input}}

    def _transform_system(self, system: JsonValue) -> list[JsonValue]:
        """Transform Anthropic system prompt to Bedrock system blocks."""
        if system is None:
            return []
        if isinstance(system, str):
            return [{"text": system}]
        if isinstance(system, list):
            # Already in blocks format (e.g. [{"type": "text", "text": "..."}])
            return [{"text": block.get("text", "")} for block in system if isinstance(block, dict)]
        return []

    def _transform_tools(self, tools: JsonValue) -> dict[str, JsonValue] | None:
        """Transform Anthropic tools to Bedrock toolConfig format."""
        if not tools:
            return None

        bedrock_tools: Final[list[JsonValue]] = [_to_bedrock_tool_spec(tool) for tool in _json_list(tools)]

        return {"tools": bedrock_tools}

    def _transform_to_invoke_model_format(
        self, request_data: Mapping[str, JsonValue], model: str
    ) -> dict[str, JsonValue]:
        """Transform to InvokeModel input format."""
        import base64
        import json

        # For InvokeModel, we need to provide the raw body that would be sent to the model
        # Remove the 'model' field from the body as it's not part of the model input
        tools: Final = request_data.get("tools")
        messages: Final = request_data.get("messages")
        claude_messages: Final = (
            anthropic_message_objects(messages)
            if isinstance(messages, list) and is_claude_model_target("bedrock", model)
            else None
        )
        body_data: Final = {
            **{k: v for k, v in request_data.items() if k != "model"},
            **(
                {"tools": tools_without_custom_field(tools, hoist_defer_loading=True, drop_custom=True)}
                if isinstance(tools, list)
                else {}
            ),
            **(
                {}
                if claude_messages is None
                else {
                    "messages": [
                        json_message_without_provider_specific_fields(message)
                        for message in strip_unsigned_thinking_from_anthropic_messages(claude_messages)
                    ]
                }
            ),
        }

        if "messages" in body_data:
            # Bedrock validates the body against the model's InvokeModel schema;
            # Anthropic Messages bodies require these fields.
            body_data.setdefault("anthropic_version", "bedrock-2023-05-31")
            body_data.setdefault("max_tokens", DEFAULT_ANTHROPIC_INVOKE_MODEL_MAX_TOKENS)

        # The CountTokens API expects invokeModel.body as a base64-encoded blob
        encoded_body: Final = base64.b64encode(json.dumps(body_data).encode()).decode()
        return {"input": {"invokeModel": {"body": encoded_body}}}

    @staticmethod
    def count_tokens_model_id(model: str) -> str:
        model_id: Final = strip_bedrock_routing_prefix(model)
        if model_id in get_bedrock_cross_region_inference_regions():
            return model_id
        return get_bedrock_base_model(model).removeprefix("bedrock/")

    def get_bedrock_count_tokens_endpoint(
        self,
        model: str,
        aws_region_name: str,
        api_base: str | None = None,
        aws_bedrock_runtime_endpoint: str | None = None,
    ) -> str:
        """
        Construct the AWS Bedrock CountTokens API endpoint using existing LiteLLM functions.

        Args:
            model: The resolved model ID from router lookup
            aws_region_name: AWS region (e.g., "eu-west-1")
            api_base: Optional custom API base URL (takes highest priority)
            aws_bedrock_runtime_endpoint: Optional custom Bedrock runtime endpoint

        Returns:
            Complete endpoint URL for CountTokens API
        """
        encoded_model_id: Final = self.encode_model_id(model_id=self.count_tokens_model_id(model))

        base_url, _ = self.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=aws_bedrock_runtime_endpoint,
            aws_region_name=aws_region_name,
        )
        return join_api_base(base_url, f"model/{encoded_model_id}/count-tokens")

    def transform_bedrock_response_to_anthropic(self, bedrock_response: Mapping[str, object]) -> dict[str, object]:
        """
        Transform Bedrock CountTokens response to Anthropic format.

        Input (Bedrock response):
        {
            "inputTokens": 123
        }

        Output (Anthropic format):
        {
            "input_tokens": 123
        }
        """
        input_tokens: Final = bedrock_response.get("inputTokens", 0)

        return {"input_tokens": input_tokens}

    def count_tokens_request_problem(
        self, request_data: Mapping[str, JsonValue], resolved_model: str, deployment_model: str
    ) -> str | None:
        if not request_data.get("model"):
            return "model parameter is required"
        messages: Final = _json_list(request_data.get("messages"))
        block_problem: Final = (
            _system_block_problem(request_data.get("system")) or _content_blocks_problem(messages)
            if _inference_validates_anthropic_blocks(resolved_model, deployment_model)
            else None
        )
        if block_problem is not None:
            return block_problem
        if self._detect_input_type(request_data) == "invokeModel":
            return "Request must contain content to count tokens" if len(request_data) <= 1 else None
        if not messages:
            return "messages parameter is required for Converse input"
        return count_tokens_messages_problem(messages)
