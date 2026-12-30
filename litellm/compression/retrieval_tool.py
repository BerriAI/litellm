"""
Build the litellm_content_retrieve tool definition for the LLM.
"""

from collections.abc import Mapping, Sequence


def _retrieval_tool_spec(available_keys: Sequence[str]) -> Mapping[str, object]:
    return {
        "name": "litellm_content_retrieve",
        "description": (
            "Retrieve the full content of a file or message that was "
            "compressed to save tokens. Use this when you need the complete "
            "content to answer accurately. Available keys: " + ", ".join(available_keys)
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "The identifier of the content to retrieve",
                    "enum": list(available_keys),
                }
            },
            "required": ["key"],
        },
    }


def build_retrieval_tool(available_keys: Sequence[str]) -> dict[str, object]:
    """
    Return an OpenAI Chat Completions tool definition that lets the model
    retrieve the full content of a compressed message.
    """
    return {
        "type": "function",
        "function": dict(_retrieval_tool_spec(available_keys)),
    }


def build_responses_retrieval_tool(available_keys: Sequence[str]) -> Mapping[str, object]:
    """
    Return an OpenAI Responses API function tool definition (flat schema)
    that lets the model retrieve the full content of a compressed item.
    """
    return {
        "type": "function",
        **_retrieval_tool_spec(available_keys),
    }
