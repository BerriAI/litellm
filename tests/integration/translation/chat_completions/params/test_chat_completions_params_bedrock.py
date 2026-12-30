from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.chat_completions.bases.bedrock_converse import CLAUDE_OPUS_5_5_TEST_CASE
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from pydantic import JsonValue

from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS, OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS

STREAMING_PARAMS: Final = frozenset({"stream", "stream_options"})

CLAUDE_OPUS_5_5_PARAMS_BASE: Final = replace(
    CLAUDE_OPUS_5_5_TEST_CASE,
    litellm_request={
        "model": "bedrock/converse/us.anthropic.claude-opus-5-5",
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "messages": [{"role": "user", "content": [{"text": "Say hello."}]}],
        "inferenceConfig": {},
        "additionalModelResponseFieldPaths": ["/usage/output_tokens_details"],
        "system": [{"text": "You are a terse assistant."}],
    },
)

_PROVIDER_MODEL: Final = "converse/us.anthropic.claude-opus-5-5"
_DROP_HINT: Final = (
    "To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
    "in the proxy config."
)


@dataclass(frozen=True, slots=True)
class RejectedWith:
    message: str


@dataclass(frozen=True, slots=True, kw_only=True)
class BedrockParamContract:
    drop_params_off: Forwarded | RejectedWith
    drop_params_on: Forwarded


def _translated(provider_request: Mapping[str, JsonValue]) -> BedrockParamContract:
    forwarded: Final = Forwarded(provider_request)
    return BedrockParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(*unsupported_params: str) -> BedrockParamContract:
    unsupported: Final = list(unsupported_params)
    return BedrockParamContract(
        drop_params_off=RejectedWith(
            f"bedrock does not support parameters: {unsupported}, for model={_PROVIDER_MODEL}. To drop these, set "
            "`litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to "
            f"use these params dynamically send allowed_openai_params={unsupported} in your request."
        ),
        drop_params_on=Forwarded({}),
    )


_MAX_TOKENS: Final = _translated({"inferenceConfig": {"maxTokens": 64}})
_WEATHER_TOOL_SPEC: Final[Mapping[str, JsonValue]] = {
    "toolSpec": {
        "inputSchema": {
            "json": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
        "name": "get_weather",
        "description": "Look up the current weather for a city.",
    }
}

CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, BedrockParamContract]] = {
    "temperature": BedrockParamContract(
        drop_params_off=RejectedWith(
            f"{_PROVIDER_MODEL} does not support temperature=0.4. Only temperature=1 is supported. {_DROP_HINT}"
        ),
        drop_params_on=Forwarded({}),
    ),
    "top_p": BedrockParamContract(
        drop_params_off=RejectedWith(f"{_PROVIDER_MODEL} does not support top_p=0.9. {_DROP_HINT}"),
        drop_params_on=Forwarded({}),
    ),
    "n": _rejected_unless_dropped("n"),
    "stop": _translated({"inferenceConfig": {"stopSequences": ["END", "STOP"]}}),
    "max_tokens": _MAX_TOKENS,
    "max_completion_tokens": _MAX_TOKENS,
    "presence_penalty": _rejected_unless_dropped("presence_penalty"),
    "frequency_penalty": _rejected_unless_dropped("frequency_penalty"),
    "logit_bias": _rejected_unless_dropped("logit_bias"),
    "logprobs": _rejected_unless_dropped("logprobs"),
    "top_logprobs": _rejected_unless_dropped("logprobs", "top_logprobs"),
    "seed": _rejected_unless_dropped("seed"),
    "user": _rejected_unless_dropped("user"),
    "safety_identifier": _rejected_unless_dropped("safety_identifier"),
    "metadata": _translated({"requestMetadata": {"ticket": "synthetic-ticket"}}),
    "store": _rejected_unless_dropped("store"),
    "service_tier": _translated({"serviceTier": {"type": "flex"}}),
    "prompt_cache_key": _rejected_unless_dropped("prompt_cache_key"),
    "prompt_cache_retention": _rejected_unless_dropped("prompt_cache_retention"),
    "reasoning_effort": _translated(
        {
            "additionalModelRequestFields": {
                "thinking": {"type": "adaptive", "display": "summarized"},
                "output_config": {"effort": "low"},
            }
        }
    ),
    "verbosity": _rejected_unless_dropped("verbosity"),
    "response_format": _translated(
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
    "tools": _translated({"toolConfig": {"tools": [_WEATHER_TOOL_SPEC]}}),
    "tool_choice": BedrockParamContract(
        drop_params_off=RejectedWith(
            f"{_PROVIDER_MODEL} does not support forced tool use (tool_choice='required' or a named tool). Use "
            "tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
            "`litellm.drop_params = True` to downgrade to 'auto' automatically."
        ),
        drop_params_on=Forwarded({"toolConfig": {"tools": [_WEATHER_TOOL_SPEC], "toolChoice": {"auto": {}}}}),
    ),
    "parallel_tool_calls": _translated(
        {
            "additionalModelRequestFields": {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
            "toolConfig": {"tools": [_WEATHER_TOOL_SPEC]},
        }
    ),
    "functions": _rejected_unless_dropped("functions"),
    "function_call": _rejected_unless_dropped("functions", "function_call"),
    "modalities": _rejected_unless_dropped("modalities"),
    "audio": _rejected_unless_dropped("modalities", "audio"),
    "prediction": _rejected_unless_dropped("prediction"),
    "web_search_options": _rejected_unless_dropped("web_search_options"),
    "include_server_side_tool_invocations": _rejected_unless_dropped("include_server_side_tool_invocations"),
    "thinking": _translated(
        {"additionalModelRequestFields": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}}
    ),
}

SILENTLY_DROPPED: Final = {
    "user": "Bedrock Converse never receives `user` and the caller gets a 200 with or without drop_params",
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so Bedrock Converse never receives it as "
    "`requestMetadata` and the caller gets a 200 with or without drop_params",
}


def test_param_table_covers_every_openai_chat_completion_param() -> None:
    assert (
        set(OPENAI_CHAT_COMPLETION_PARAMS) - OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS - STREAMING_PARAMS
        <= set(CHAT_COMPLETIONS_PARAMS)
        == set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", CLAUDE_OPUS_5_5_PARAM_CONTRACTS)
def test_chat_completions_params_bedrock(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in SILENTLY_DROPPED:
        pytest.skip(f"BUG: {SILENTLY_DROPPED[param]}")
    contract: Final = CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param]
    outcome: Final = contract.drop_params_on if drop_params else contract.drop_params_off
    if isinstance(outcome, Forwarded):
        assert_param_contract(
            CLAUDE_OPUS_5_5_PARAMS_BASE,
            "bedrock",
            param,
            ParamContract(drop_params_off=outcome, drop_params_on=outcome),
            drop_params,
            gateway,
            provider,
        )
        return
    response: Final = gateway.request(
        "POST",
        CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_endpoint,
        {
            **CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_request,
            **CHAT_COMPLETIONS_PARAMS[param],
            **({} if drop_params is None else {"drop_params": drop_params}),
        },
    )
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {outcome.message}\n\nLiteLLM: model group "
                f"'{CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_request['model']}' failed with the error above. "
                "No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        },
    )
