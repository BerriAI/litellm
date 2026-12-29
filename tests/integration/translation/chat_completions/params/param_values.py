from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import JsonValue

_WEATHER_PARAMETERS: Final[Mapping[str, JsonValue]] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up the current weather for a city.",
        "parameters": _WEATHER_PARAMETERS,
    },
}

CHAT_COMPLETIONS_PARAMS: Final[Mapping[str, Mapping[str, JsonValue]]] = MappingProxyType(
    {
        "temperature": {"temperature": 0.4},
        "top_p": {"top_p": 0.9},
        "n": {"n": 2},
        "stop": {"stop": ["END", "STOP"]},
        "max_tokens": {"max_tokens": 64},
        "max_completion_tokens": {"max_completion_tokens": 64},
        "presence_penalty": {"presence_penalty": 0.5},
        "frequency_penalty": {"frequency_penalty": 0.25},
        "logit_bias": {"logit_bias": {"1734": -100}},
        "logprobs": {"logprobs": True},
        "top_logprobs": {"logprobs": True, "top_logprobs": 3},
        "seed": {"seed": 7},
        "user": {"user": "synthetic-end-user"},
        "safety_identifier": {"safety_identifier": "synthetic-safety-identifier"},
        "metadata": {"metadata": {"ticket": "synthetic-ticket"}},
        "store": {"store": True},
        "service_tier": {"service_tier": "flex"},
        "prompt_cache_key": {"prompt_cache_key": "synthetic-cache-key"},
        "prompt_cache_retention": {"prompt_cache_retention": "24h"},
        "reasoning_effort": {"reasoning_effort": "low"},
        "verbosity": {"verbosity": "low"},
        "response_format": {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "greeting",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"greeting": {"type": "string"}},
                        "required": ["greeting"],
                        "additionalProperties": False,
                    },
                },
            }
        },
        "tools": {"tools": [_WEATHER_TOOL]},
        "tool_choice": {
            "tools": [_WEATHER_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        },
        "parallel_tool_calls": {"tools": [_WEATHER_TOOL], "parallel_tool_calls": False},
        "functions": {
            "functions": [
                {
                    "name": "get_weather",
                    "description": "Look up the current weather for a city.",
                    "parameters": _WEATHER_PARAMETERS,
                }
            ]
        },
        "function_call": {
            "functions": [
                {
                    "name": "get_weather",
                    "description": "Look up the current weather for a city.",
                    "parameters": _WEATHER_PARAMETERS,
                }
            ],
            "function_call": {"name": "get_weather"},
        },
        "modalities": {"modalities": ["text"]},
        "audio": {"modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "wav"}},
        "prediction": {"prediction": {"type": "content", "content": "Hello."}},
        "web_search_options": {"web_search_options": {"search_context_size": "low"}},
        "include_server_side_tool_invocations": {"include_server_side_tool_invocations": True},
        "thinking": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    }
)
