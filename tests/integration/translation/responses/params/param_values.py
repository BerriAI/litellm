from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import JsonValue

_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "type": "function",
    "name": "get_weather",
    "description": "Look up the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "strict": True,
}

RESPONSES_PARAMS: Final[Mapping[str, Mapping[str, JsonValue]]] = MappingProxyType(
    {
        "include": {"include": ["reasoning.encrypted_content"]},
        "instructions": {"instructions": "Answer in one short sentence."},
        "max_output_tokens": {"max_output_tokens": 48},
        "metadata": {"metadata": {"ticket": "synthetic-ticket"}},
        "parallel_tool_calls": {"tools": [_WEATHER_TOOL], "parallel_tool_calls": False},
        "conversation": {"conversation": "conv_synthetic_conversation"},
        "previous_response_id": {"previous_response_id": "resp_synthetic_previous_response"},
        "reasoning": {"reasoning": {"effort": "low", "summary": "auto"}},
        "store": {"store": False},
        "storage_routing": {"storage_routing": {"routing_key": "synthetic-routing-key"}},
        "background": {"background": True},
        "background_options": {"background": True, "background_options": {"completion_window": "2h"}},
        "temperature": {"temperature": 0.4},
        "text": {
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "greeting",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"greeting": {"type": "string"}},
                        "required": ["greeting"],
                        "additionalProperties": False,
                    },
                },
                "verbosity": "low",
            }
        },
        "tool_choice": {"tools": [_WEATHER_TOOL], "tool_choice": {"type": "function", "name": "get_weather"}},
        "tools": {"tools": [_WEATHER_TOOL]},
        "top_p": {"top_p": 0.9},
        "truncation": {"truncation": "auto"},
        "user": {"user": "synthetic-end-user"},
        "service_tier": {"service_tier": "flex"},
        "safety_identifier": {"safety_identifier": "synthetic-safety-identifier"},
        "prompt": {"prompt": {"id": "pmpt_synthetic_prompt", "version": "2", "variables": {"city": "Paris"}}},
        "max_tool_calls": {"tools": [_WEATHER_TOOL], "max_tool_calls": 2},
        "prompt_cache_key": {"prompt_cache_key": "synthetic-cache-key"},
        "prompt_cache_retention": {"prompt_cache_retention": "24h"},
        "prompt_cache_options": {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}},
        "moderation": {"moderation": {"model": "omni-moderation-latest"}},
        "top_logprobs": {"top_logprobs": 3},
        "partial_images": {"partial_images": 2},
        "context_management": {"context_management": [{"type": "compaction", "compact_threshold": 200000}]},
    }
)
