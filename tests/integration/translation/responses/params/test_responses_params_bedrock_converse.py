from collections.abc import Mapping
from dataclasses import replace
from typing import Final, get_type_hints

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.responses.bases.bedrock_converse import CLAUDE_OPUS_5_5_TEST_CASE
from integration.translation.responses.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Refused,
    assert_param_contract,
)
from integration.translation.responses.params.param_values import RESPONSES_PARAMS
from pydantic import JsonValue

from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

STREAMING_PARAMS: Final = frozenset({"stream", "stream_options"})

_MODEL: Final = "converse/us.anthropic.claude-opus-5-5"
_FAILED_WITHOUT_FALLBACK: Final = (
    f"\n\nLiteLLM: model group 'bedrock/{_MODEL}' failed with the error above. No fallback was attempted."
)
_HOW_TO_DROP: Final = (
    "To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
    "in the proxy config."
)
_BRIDGE_CANNOT_TRANSLATE: Final = " The Responses API to chat completions bridge cannot translate them."

_THINKING: Final[Mapping[str, JsonValue]] = {"type": "adaptive", "display": "summarized"}
_CONVERSE_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "toolSpec": {
        "inputSchema": {
            "json": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
        "name": "get_weather",
        "description": "Look up the current weather for a city.",
    }
}
_ECHOED_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "name": "get_weather",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "strict": True,
    "type": "function",
    "defer_loading": None,
    "description": "Look up the current weather for a city.",
}


def _refused(message: str) -> Refused:
    return Refused(
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {message}{_FAILED_WITHOUT_FALLBACK}",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        }
    )


def _translated(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _unsupported_unless_dropped(
    param: str, *, bridge: bool = False, dropped: Forwarded = Forwarded({})
) -> ParamContract:
    return ParamContract(
        drop_params_off=_refused(
            f"bedrock does not support parameters: ['{param}'], for model={_MODEL}."
            f"{_BRIDGE_CANNOT_TRANSLATE if bridge else ''} To drop these, set `litellm.drop_params=True` or for "
            "proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to use these params dynamically "
            f"send allowed_openai_params=['{param}'] in your request."
        ),
        drop_params_on=dropped,
    )


def _refused_unless_dropped(message: str, dropped: Forwarded = Forwarded({})) -> ParamContract:
    return ParamContract(drop_params_off=_refused(message), drop_params_on=dropped)


CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "include": _translated({}),
    "instructions": _translated({"system": [{"text": "Answer in one short sentence."}]}),
    "max_output_tokens": _translated({"inferenceConfig": {"maxTokens": 48}}),
    "metadata": _translated({}),
    "parallel_tool_calls": _translated(
        {
            "additionalModelRequestFields": {
                "thinking": _THINKING,
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
                "output_config": {"effort": "high"},
            },
            "toolConfig": {"tools": [_CONVERSE_WEATHER_TOOL]},
        }
    ),
    "conversation": _translated(
        {
            "additionalModelRequestFields": {
                "thinking": _THINKING,
                "conversation": "conv_synthetic_conversation",
                "output_config": {"effort": "high"},
            }
        }
    ),
    "previous_response_id": _translated({}),
    "reasoning": _translated(
        {"additionalModelRequestFields": {"thinking": _THINKING, "output_config": {"effort": "low"}}}
    ),
    "store": _translated({}),
    "storage_routing": _unsupported_unless_dropped("storage_routing", bridge=True),
    "background": _translated({}),
    "background_options": _translated({}),
    "temperature": _refused_unless_dropped(
        f"{_MODEL} does not support temperature=0.4. Only temperature=1 is supported. {_HOW_TO_DROP}"
    ),
    "text": _unsupported_unless_dropped(
        "verbosity",
        dropped=Forwarded(
            {
                "outputConfig": {
                    "textFormat": {
                        "type": "json_schema",
                        "structure": {
                            "jsonSchema": {
                                "schema": '{"type": "object", "properties": {"greeting": {"type": "string"}}, '
                                '"required": ["greeting"], "additionalProperties": false}',
                                "name": "greeting",
                            }
                        },
                    }
                }
            }
        ),
    ),
    "tool_choice": _refused_unless_dropped(
        f"{_MODEL} does not support forced tool use (tool_choice='required' or a named tool). Use "
        "tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
        "`litellm.drop_params = True` to downgrade to 'auto' automatically.",
        Forwarded({"toolConfig": {"tools": [_CONVERSE_WEATHER_TOOL], "toolChoice": {"auto": {}}}}),
    ),
    "tools": _translated({"toolConfig": {"tools": [_CONVERSE_WEATHER_TOOL]}}),
    "top_p": _refused_unless_dropped(f"{_MODEL} does not support top_p=0.9. {_HOW_TO_DROP}"),
    "truncation": _translated({}),
    "user": _translated({}),
    "service_tier": _translated({"serviceTier": {"type": "flex"}}),
    "safety_identifier": _unsupported_unless_dropped("safety_identifier"),
    "prompt": _translated({}),
    "max_tool_calls": _unsupported_unless_dropped(
        "max_tool_calls", bridge=True, dropped=Forwarded({"toolConfig": {"tools": [_CONVERSE_WEATHER_TOOL]}})
    ),
    "prompt_cache_key": _unsupported_unless_dropped("prompt_cache_key"),
    "prompt_cache_retention": _unsupported_unless_dropped("prompt_cache_retention"),
    "prompt_cache_options": _unsupported_unless_dropped("prompt_cache_options", bridge=True),
    "moderation": _unsupported_unless_dropped("moderation", bridge=True),
    "top_logprobs": _unsupported_unless_dropped("top_logprobs"),
    "partial_images": _unsupported_unless_dropped("partial_images", bridge=True),
    "context_management": _translated(
        {
            "additionalModelRequestFields": {
                "thinking": _THINKING,
                "context_management": {
                    "edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 200000}}]
                },
                "output_config": {"effort": "high"},
                "anthropic_beta": ["compact-2026-01-12"],
            }
        }
    ),
}

ECHOED_IN_RESPONSE: Final[Mapping[str, Mapping[str, JsonValue]]] = {
    "instructions": {"instructions": "Answer in one short sentence."},
    "max_output_tokens": {"max_output_tokens": 48},
    "metadata": {"metadata": {"ticket": "synthetic-ticket"}},
    "parallel_tool_calls": {"tools": [_ECHOED_WEATHER_TOOL]},
    "previous_response_id": {"previous_response_id": "resp_synthetic_previous_response"},
    "reasoning": {"reasoning": {"effort": "low", "summary": "auto"}},
    "store": {"store": False},
    "temperature": {"temperature": 0.4},
    "text": {
        "text": {
            "format": {
                "name": "greeting",
                "schema": {
                    "type": "object",
                    "properties": {"greeting": {"type": "string"}},
                    "required": ["greeting"],
                    "additionalProperties": False,
                },
                "type": "json_schema",
                "strict": True,
            },
            "verbosity": "low",
        }
    },
    "tool_choice": {"tool_choice": {"name": "get_weather", "type": "function"}, "tools": [_ECHOED_WEATHER_TOOL]},
    "tools": {"tools": [_ECHOED_WEATHER_TOOL]},
    "top_p": {"top_p": 0.9},
    "truncation": {"truncation": "auto"},
    "user": {"user": "synthetic-end-user"},
    "max_tool_calls": {"tools": [_ECHOED_WEATHER_TOOL]},
}

SILENTLY_IGNORED: Final[Mapping[str, str]] = {
    "include": "`include` never reaches Bedrock and the caller gets a 200 without drop_params",
    "truncation": "`truncation` never reaches Bedrock and the caller gets a 200 that echoes it without drop_params",
    "user": "`user` never reaches Bedrock and the caller gets a 200 that echoes it without drop_params",
    "background": "`background` is ignored and the caller gets a synchronous 200 without drop_params",
    "background_options": "`background_options` is ignored and the caller gets a synchronous 200 without drop_params",
    "prompt": "the `prompt` template reference is ignored and the caller gets a 200 without drop_params",
}

LEAKED_TO_PROVIDER: Final[Mapping[str, str]] = {
    "conversation": (
        "the OpenAI `conversation` id is sent to Bedrock inside additionalModelRequestFields, even with drop_params"
    ),
}


def test_param_contracts_cover_every_responses_api_param() -> None:
    assert (
        set(get_type_hints(ResponsesAPIOptionalRequestParams)) - STREAMING_PARAMS
        <= set(RESPONSES_PARAMS)
        == set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", RESPONSES_PARAMS)
def test_responses_params_bedrock_converse_claude_opus_5_5(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in LEAKED_TO_PROVIDER:
        pytest.skip(f"BUG: {LEAKED_TO_PROVIDER[param]}")
    if param in SILENTLY_IGNORED and not drop_params:
        pytest.skip(f"BUG: {SILENTLY_IGNORED[param]}")
    assert_param_contract(
        replace(
            CLAUDE_OPUS_5_5_TEST_CASE,
            expected_litellm_response={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_litellm_response,
                **ECHOED_IN_RESPONSE.get(param, {}),
            },
        ),
        param,
        CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param],
        drop_params,
        gateway,
        provider,
    )
