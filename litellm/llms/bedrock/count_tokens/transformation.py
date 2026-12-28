"""
AWS Bedrock CountTokens API transformation logic.

This module handles the transformation of requests from Anthropic Messages API format
to AWS Bedrock's CountTokens API format and vice versa.
"""

import copy
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal

from pydantic import JsonValue

from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import (
    anthropic_message_objects,
    context_management_betas,
    context_management_with_edits,
    eager_input_streaming_flag,
    is_claude_model_target,
    json_message_without_provider_specific_fields,
    strip_unsigned_thinking_from_anthropic_messages,
    tools_without_custom_field,
)
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.common_utils import (
    BEDROCK_INVOKE_CONTEXT_MANAGEMENT_EDIT_BETAS,
    ensure_bedrock_anthropic_messages_tool_names,
    get_bedrock_base_model,
    get_bedrock_cross_region_inference_regions,
    normalize_tool_input_schema_types_for_bedrock_invoke,
    strip_bedrock_routing_prefix,
    tools_without_eager_input_streaming,
)
from litellm.types.llms.anthropic import ANTHROPIC_EFFORT_BETA_HEADER
from litellm.types.router import GenericLiteLLMParams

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


def _sanitized_bedrock_tool_name(raw_name: JsonValue) -> str:
    name: Final = re.sub(r"[^a-zA-Z0-9_]", "_", raw_name if isinstance(raw_name, str) else "")
    prefixed: Final = name if not name or name[0].isalpha() else f"t_{name}"
    return prefixed[:64]


def _invoke_max_tokens(thinking: JsonValue) -> int:
    budget_tokens: Final = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
    return (
        max(DEFAULT_ANTHROPIC_INVOKE_MODEL_MAX_TOKENS, budget_tokens + 1)
        if isinstance(budget_tokens, int) and not isinstance(budget_tokens, bool)
        else DEFAULT_ANTHROPIC_INVOKE_MODEL_MAX_TOKENS
    )


def _eager_input_streaming_problem(tool: JsonValue) -> str | None:
    try:
        eager_input_streaming_flag(tool)
    except UnsupportedParamsError as error:
        return error.message
    return None


def _invoke_model_tools(tools: Sequence[object]) -> Sequence[object]:
    without_custom: Final = tools_without_custom_field(tools, hoist_defer_loading=True, drop_custom=True)
    return tools_without_eager_input_streaming({"tools": without_custom}) or without_custom


def _shaped_for_bedrock_invoke(body: Mapping[str, JsonValue], model: str) -> Mapping[str, JsonValue]:
    from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig,
    )

    shaped: Final = copy.deepcopy(dict(body))
    AmazonAnthropicClaudeMessagesConfig()._remove_ttl_from_cache_control(  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]  # the invoke transform's own in-place step, shared as the Rust bridge shares it
        anthropic_messages_request=shaped, model=model
    )
    normalize_tool_input_schema_types_for_bedrock_invoke(shaped)
    ensure_bedrock_anthropic_messages_tool_names(shaped)
    return _with_invoke_betas(_without_output_config_effort(_with_invoke_context_management(shaped)), model)


def _without_output_config_effort(body: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    output_config: Final = body.get("output_config")
    if (
        not isinstance(output_config, dict)
        or "effort" not in output_config
        or ANTHROPIC_EFFORT_BETA_HEADER in _json_list(body.get("anthropic_beta"))
    ):
        return body
    remaining: Final = {key: value for key, value in output_config.items() if key != "effort"}
    without_output_config: Final = {key: value for key, value in body.items() if key != "output_config"}
    return {**without_output_config, "output_config": remaining} if remaining else without_output_config


def _is_anthropic_message(message: JsonValue) -> bool:
    content: Final = message.get("content") if isinstance(message, dict) else None
    return isinstance(content, str) or (
        isinstance(content, list) and all(isinstance(block, dict) and "type" in block for block in content)
    )


def _is_anthropic_tool(tool: JsonValue) -> bool:
    return isinstance(tool, dict) and isinstance(tool.get("type", ""), str)


def _with_invoke_betas(body: Mapping[str, JsonValue], model: str) -> Mapping[str, JsonValue]:
    from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig,
    )

    messages: Final = body.get("messages")
    if (
        not is_claude_model_target("bedrock", model)
        or not isinstance(messages, list)
        or not all(map(_is_anthropic_message, messages))
    ):
        return body
    tools: Final = [tool for tool in _json_list(body.get("tools")) if _is_anthropic_tool(tool)]
    invoke_betas: Final = AmazonAnthropicClaudeMessagesConfig()._get_bedrock_invoke_anthropic_beta_headers(  # pyright: ignore[reportPrivateUsage]  # the betas inference sends for this body, so the count sends the same
        model=model,
        messages=[dict(message) for message in messages if isinstance(message, dict)],
        anthropic_messages_optional_request_params={
            **{key: value for key, value in body.items() if key not in ("model", "messages", "tools")},
            **({"tools": tools} if tools else {}),
        },
        headers={},
        anthropic_messages_request=dict(body),
        injected_thinking_for_clear_thinking=False,
        litellm_params=GenericLiteLLMParams(),
    )
    sent_betas: Final = _json_list(body.get("anthropic_beta"))
    added_betas: Final = [beta for beta in invoke_betas if beta not in sent_betas]
    return {**body, "anthropic_beta": [*sent_betas, *added_betas]} if added_betas else body


def _invoke_supports_edit(edit: JsonValue) -> bool:
    edit_type: Final = edit.get("type") if isinstance(edit, dict) else None
    return isinstance(edit_type, str) and edit_type in BEDROCK_INVOKE_CONTEXT_MANAGEMENT_EDIT_BETAS


def invoke_context_management(context_management: JsonValue) -> Mapping[str, JsonValue]:
    spec: Final = context_management_with_edits(context_management)
    edits: Final = spec.get("edits") if isinstance(spec, dict) else None
    supported_edits: Final = tuple(filter(_invoke_supports_edit, edits if isinstance(edits, list) else ()))
    if not isinstance(spec, dict) or not supported_edits:
        return MappingProxyType({})
    supported_spec: Final[JsonValue] = {**spec, "edits": list(supported_edits)}
    return MappingProxyType(
        {
            "context_management": supported_spec,
            "anthropic_beta": list(context_management_betas(supported_spec)),
        }
    )


def _with_invoke_context_management(body: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    native: Final = invoke_context_management(body.get("context_management"))
    without_context_management: Final = {key: value for key, value in body.items() if key != "context_management"}
    if not native:
        return without_context_management
    sent_betas: Final = _json_list(body.get("anthropic_beta"))
    return {
        **without_context_management,
        "context_management": native["context_management"],
        "anthropic_beta": [
            *sent_betas,
            *(beta for beta in _json_list(native["anthropic_beta"]) if beta not in sent_betas),
        ],
    }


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
        shaped: Final = (
            request_data
            if self.count_tokens_model_id(model) in get_bedrock_cross_region_inference_regions()
            else _shaped_for_bedrock_invoke(request_data, model)
        )
        input_type: Final = self._detect_input_type(shaped)

        if input_type == "converse":
            return self._transform_to_converse_format(shaped)
        else:
            return self._transform_to_invoke_model_format(shaped, model)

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
            **{k: v for k, v in request_data.items() if k != "model" and not (k == "tools" and v is None)},
            **({"tools": _invoke_model_tools(tools)} if isinstance(tools, list) else {}),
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
            body_data.setdefault("max_tokens", _invoke_max_tokens(request_data.get("thinking")))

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

    def count_tokens_request_problem(self, request_data: Mapping[str, JsonValue], model: str) -> str | None:
        if not request_data.get("model"):
            return "model parameter is required"
        eager_problem: Final = (
            next(filter(None, map(_eager_input_streaming_problem, _json_list(request_data.get("tools")))), None)
            if is_claude_model_target("bedrock", model)
            else None
        )
        if eager_problem is not None:
            return eager_problem
        if self._detect_input_type(request_data) == "invokeModel":
            return "Request must contain content to count tokens" if len(request_data) <= 1 else None
        messages: Final = _json_list(request_data.get("messages"))
        if not messages:
            return "messages parameter is required for Converse input"
        return count_tokens_messages_problem(messages)
