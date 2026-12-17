"""
Code execution tool definitions for LiteLLM Skills

The `litellm_code_execution` tool is injected by SkillsInjectionHook, which runs the
code execution loop in litellm/proxy/hooks/litellm_skills/main.py.
"""

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import TypedDict

from typing_extensions import ReadOnly


class _ToolParameterSchema(TypedDict, total=False):
    type: ReadOnly[str]
    description: ReadOnly[str]


class _ToolArgumentSchema(TypedDict, total=False):
    type: ReadOnly[str]
    properties: ReadOnly[Mapping[str, _ToolParameterSchema]]
    required: ReadOnly[Sequence[str]]


class _OpenAIToolFunction(TypedDict, total=False):
    name: ReadOnly[str]
    description: ReadOnly[str]
    parameters: ReadOnly[_ToolArgumentSchema]


class _OpenAIToolSpec(TypedDict, total=False):
    type: ReadOnly[str]
    function: ReadOnly[_OpenAIToolFunction]


class _AnthropicToolSpec(TypedDict, total=False):
    name: ReadOnly[str]
    description: ReadOnly[str]
    input_schema: ReadOnly[_ToolArgumentSchema]


class LiteLLMInternalTools(str, Enum):
    """
    Enum for internal LiteLLM tools that are injected into requests.

    These tools are handled automatically by LiteLLM hooks and are not
    passed to the underlying LLM provider directly.
    """

    CODE_EXECUTION = "litellm_code_execution"


def get_litellm_code_execution_tool() -> _OpenAIToolSpec:
    """
    Returns the litellm_code_execution tool definition in OpenAI format.

    This tool enables automatic code execution in a sandboxed environment
    when skills include executable Python code.
    """
    return {
        "type": "function",
        "function": {
            "name": LiteLLMInternalTools.CODE_EXECUTION.value,
            "description": "Execute Python code in a sandboxed environment. Use this to run code that generates files, processes data, or performs computations. Generated files will be returned directly.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python code to execute"}},
                "required": ["code"],
            },
        },
    }


def get_litellm_code_execution_tool_anthropic() -> _AnthropicToolSpec:
    """
    Returns the litellm_code_execution tool definition in Anthropic/messages API format.

    This tool enables automatic code execution in a sandboxed environment
    when skills include executable Python code.
    """
    return {
        "name": LiteLLMInternalTools.CODE_EXECUTION.value,
        "description": "Execute Python code in a sandboxed environment. Use this to run code that generates files, processes data, or performs computations. Generated files will be returned directly.",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python code to execute"}},
            "required": ["code"],
        },
    }
