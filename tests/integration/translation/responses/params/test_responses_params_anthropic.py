from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Final, get_type_hints

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.responses.bases.anthropic import CLAUDE_OPUS_5_5_TEST_CASE
from integration.translation.responses.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Refused,
    assert_param_contract,
)
from integration.translation.responses.params.param_values import RESPONSES_PARAMS
from integration.translation.runner import assert_translation
from pydantic import JsonValue

from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

STREAMING_PARAMS: Final = frozenset({"stream", "stream_options"})

_HOW_TO_DROP: Final = (
    "To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
    "in the proxy config."
)
_WEATHER_SCHEMA: Final[Mapping[str, JsonValue]] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_PROVIDER_WEATHER_TOOLS: Final[Mapping[str, JsonValue]] = {
    "tools": [
        {
            "name": "get_weather",
            "input_schema": _WEATHER_SCHEMA,
            "type": "custom",
            "description": "Look up the current weather for a city.",
            "strict": True,
        }
    ]
}
_RESPONSE_WEATHER_TOOLS: Final[Mapping[str, JsonValue]] = {
    "tools": [
        {
            "name": "get_weather",
            "parameters": _WEATHER_SCHEMA,
            "strict": True,
            "type": "function",
            "defer_loading": None,
            "description": "Look up the current weather for a city.",
        }
    ]
}
_GREETING_SCHEMA: Final[Mapping[str, JsonValue]] = {
    "type": "object",
    "properties": {"greeting": {"type": "string"}},
    "required": ["greeting"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class AnthropicParamContract:
    """What Anthropic receives and what the caller gets back when the param reaches the provider, and the error the
    caller gets instead while drop_params is off when LiteLLM refuses the param."""

    refusal_unless_dropped: str | None = None
    provider_request: Mapping[str, JsonValue] = field(default_factory=dict)
    provider_headers: Mapping[str, str] = field(default_factory=dict)
    litellm_response: Mapping[str, JsonValue] = field(default_factory=dict)


def _unsupported(param: str, *, bridge: bool) -> str:
    bridge_note: Final = " The Responses API to chat completions bridge cannot translate them." if bridge else ""
    return (
        f"anthropic does not support parameters: ['{param}'], for model=claude-opus-5-5.{bridge_note} To drop these, "
        "set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to "
        f"use these params dynamically send allowed_openai_params=['{param}'] in your request."
    )


CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, AnthropicParamContract]] = {
    "include": AnthropicParamContract(),
    "instructions": AnthropicParamContract(
        provider_request={"system": [{"type": "text", "text": "Answer in one short sentence."}]},
        litellm_response={"instructions": "Answer in one short sentence."},
    ),
    "max_output_tokens": AnthropicParamContract(
        provider_request={"max_tokens": 48}, litellm_response={"max_output_tokens": 48}
    ),
    "metadata": AnthropicParamContract(litellm_response={"metadata": {"ticket": "synthetic-ticket"}}),
    "parallel_tool_calls": AnthropicParamContract(
        provider_request={
            **_PROVIDER_WEATHER_TOOLS,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        },
        litellm_response=_RESPONSE_WEATHER_TOOLS,
    ),
    "previous_response_id": AnthropicParamContract(
        litellm_response={"previous_response_id": "resp_synthetic_previous_response"}
    ),
    "reasoning": AnthropicParamContract(
        provider_request={"output_config": {"effort": "low"}},
        litellm_response={"reasoning": {"effort": "low", "summary": "auto"}},
    ),
    "store": AnthropicParamContract(litellm_response={"store": False}),
    "storage_routing": AnthropicParamContract(refusal_unless_dropped=_unsupported("storage_routing", bridge=True)),
    "temperature": AnthropicParamContract(
        refusal_unless_dropped="claude-opus-5-5 does not support temperature=0.4. Only temperature=1 is supported. "
        f"{_HOW_TO_DROP}",
        litellm_response={"temperature": 0.4},
    ),
    "text": AnthropicParamContract(
        refusal_unless_dropped=_unsupported("verbosity", bridge=False),
        provider_request={"output_format": {"type": "json_schema", "schema": _GREETING_SCHEMA}},
        provider_headers={"anthropic-beta": "structured-outputs-2025-11-13"},
        litellm_response={
            "text": {
                "format": {"name": "greeting", "schema": _GREETING_SCHEMA, "type": "json_schema", "strict": True},
                "verbosity": "low",
            }
        },
    ),
    "tool_choice": AnthropicParamContract(
        refusal_unless_dropped="claude-opus-5-5 does not support forced tool use (tool_choice='required' or a named "
        "tool). Use tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
        "`litellm.drop_params = True` to downgrade to 'auto' automatically.",
        provider_request={**_PROVIDER_WEATHER_TOOLS, "tool_choice": {"type": "auto"}},
        litellm_response={**_RESPONSE_WEATHER_TOOLS, "tool_choice": {"name": "get_weather", "type": "function"}},
    ),
    "tools": AnthropicParamContract(provider_request=_PROVIDER_WEATHER_TOOLS, litellm_response=_RESPONSE_WEATHER_TOOLS),
    "top_p": AnthropicParamContract(
        refusal_unless_dropped=_unsupported("top_p", bridge=False), litellm_response={"top_p": 0.9}
    ),
    "user": AnthropicParamContract(
        provider_request={"metadata": {"user_id": "synthetic-end-user"}},
        litellm_response={"user": "synthetic-end-user"},
    ),
    "service_tier": AnthropicParamContract(
        refusal_unless_dropped="claude-opus-5-5 does not support service_tier='flex'. Anthropic accepts 'auto', "
        f"'standard_only', or OpenAI's 'default' (sent as 'standard_only'). {_HOW_TO_DROP}"
    ),
    "safety_identifier": AnthropicParamContract(refusal_unless_dropped=_unsupported("safety_identifier", bridge=False)),
    "max_tool_calls": AnthropicParamContract(
        refusal_unless_dropped=_unsupported("max_tool_calls", bridge=True),
        provider_request=_PROVIDER_WEATHER_TOOLS,
        litellm_response=_RESPONSE_WEATHER_TOOLS,
    ),
    "prompt_cache_key": AnthropicParamContract(refusal_unless_dropped=_unsupported("prompt_cache_key", bridge=False)),
    "prompt_cache_retention": AnthropicParamContract(
        refusal_unless_dropped=_unsupported("prompt_cache_retention", bridge=False)
    ),
    "prompt_cache_options": AnthropicParamContract(
        refusal_unless_dropped=_unsupported("prompt_cache_options", bridge=True)
    ),
    "moderation": AnthropicParamContract(refusal_unless_dropped=_unsupported("moderation", bridge=True)),
    "top_logprobs": AnthropicParamContract(refusal_unless_dropped=_unsupported("top_logprobs", bridge=False)),
    "partial_images": AnthropicParamContract(refusal_unless_dropped=_unsupported("partial_images", bridge=True)),
    "context_management": AnthropicParamContract(
        provider_request={
            "context_management": {
                "edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 200000}}]
            }
        },
        provider_headers={"anthropic-beta": "compact-2026-01-12"},
    ),
}

KNOWN_BUGS: Final[Mapping[str, str]] = {
    "conversation": "`conversation` is forwarded to Anthropic unchanged as a top-level field the Messages request "
    "does not define, with or without drop_params",
    "background": "`background: true` is ignored, so the caller waits for a completed response with or without "
    "drop_params",
    "background_options": "`background_options` is ignored together with `background`, so the caller waits for a "
    "completed response with or without drop_params",
    "truncation": "`truncation: auto` is echoed back on a 200 while Anthropic receives the full untruncated request, "
    "with or without drop_params",
    "prompt": "the stored `prompt` reference is ignored, so Anthropic never receives the prompt template and the "
    "caller gets a 200 with or without drop_params",
}


def test_param_table_covers_every_responses_api_param() -> None:
    assert (
        set(get_type_hints(ResponsesAPIOptionalRequestParams)) - STREAMING_PARAMS
        <= set(RESPONSES_PARAMS)
        == set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS) | set(KNOWN_BUGS)
    )
    assert not set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS) & set(KNOWN_BUGS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", tuple(RESPONSES_PARAMS))
def test_responses_params_anthropic(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    contract: Final = CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param]
    forwarded: Final = Forwarded(contract.provider_request)
    assert_param_contract(
        replace(
            CLAUDE_OPUS_5_5_TEST_CASE,
            expected_provider_headers={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_provider_headers,
                **contract.provider_headers,
            },
            expected_litellm_response={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_litellm_response,
                **contract.litellm_response,
            },
        ),
        param,
        ParamContract(
            drop_params_off=forwarded
            if contract.refusal_unless_dropped is None
            else Refused(
                {
                    "error": {
                        "message": f"litellm.UnsupportedParamsError: {contract.refusal_unless_dropped}\n\nLiteLLM: "
                        "model group 'anthropic/claude-opus-5-5' failed with the error above. No fallback was "
                        "attempted.",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "400",
                    }
                }
            ),
            drop_params_on=forwarded,
        ),
        drop_params,
        gateway,
        provider,
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
def test_json_schema_text_format_without_verbosity_reaches_anthropic(
    drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    text_format: Final = RESPONSES_PARAMS["text"]["text"]["format"]
    assert_translation(
        replace(
            CLAUDE_OPUS_5_5_TEST_CASE,
            scenario=f"text-format-only-drop_params-{drop_params}",
            litellm_request={
                **CLAUDE_OPUS_5_5_TEST_CASE.litellm_request,
                "text": {"format": text_format},
                **({} if drop_params is None else {"drop_params": drop_params}),
            },
            expected_provider_request={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_provider_request,
                "output_format": {"type": "json_schema", "schema": _GREETING_SCHEMA},
            },
            expected_provider_headers={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_provider_headers,
                "anthropic-beta": "structured-outputs-2025-11-13",
            },
            expected_litellm_response={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_litellm_response,
                "text": {
                    "format": {"name": "greeting", "schema": _GREETING_SCHEMA, "type": "json_schema", "strict": True}
                },
            },
        ),
        gateway,
        provider,
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
def test_unknown_previous_response_id_without_resent_history_is_refused(
    drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    refused: Final = Refused(
        {
            "error": {
                "message": "litellm.BadRequestError: Previous response with id 'resp_synthetic_previous_response' not "
                "found. LiteLLM rebuilds this model's conversation from the LiteLLM proxy's spend logs, so the id must "
                "be a response this proxy served and already logged, with a database, `disable_spend_logs` left off, "
                "and `store_prompts_in_spend_logs: true` in general_settings and not turned off in the key's or team's "
                "metadata.\n\nLiteLLM: model group 'anthropic/claude-opus-5-5' failed with the error above. No "
                "fallback was attempted.",
                "type": "invalid_request_error",
                "param": "previous_response_id",
                "code": "400",
                "provider_specific_fields": {"code": "previous_response_not_found"},
            }
        }
    )
    assert_param_contract(
        replace(
            CLAUDE_OPUS_5_5_TEST_CASE,
            litellm_request={**CLAUDE_OPUS_5_5_TEST_CASE.litellm_request, "input": "Say hello."},
        ),
        "previous_response_id",
        ParamContract(drop_params_off=refused, drop_params_on=refused),
        drop_params,
        gateway,
        provider,
    )
