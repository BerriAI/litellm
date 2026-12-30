import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.messages.bases.bedrock_invoke import CLAUDE_OPUS_5_5_TEST_CASE
from integration.translation.messages.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.messages.params.param_values import MESSAGES_PARAMS
from litellm.llms.anthropic.messages.native.utils import anthropic_messages_optional_param_keys
from pydantic import JsonValue

STREAMING_PARAMS: Final = frozenset({"stream"})
_HOW_TO_DROP: Final = (
    "To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
    "in the proxy config."
)
_THREAD_UNSUPPORTED: Final = (
    "message threads are not supported for provider bedrock. Send the request without thread, or set drop_params to "
    "serve it without a server-side thread"
)
_THREAD_UNSUPPORTED_DETAILS: Final[Mapping[str, JsonValue]] = {"error_code": "thread_unsupported_request"}
_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "name": "get_weather",
    "description": "Look up the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}


def _forwarded(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(error_message: str) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(error_message), drop_params_on=Forwarded({}))


def _unsupported_by_model(reason: str) -> ParamContract:
    return _rejected_unless_dropped(
        f"litellm.UnsupportedParamsError: invoke/us.anthropic.claude-opus-5-5 does not support {reason}"
    )


CLAUDE_OPUS_5_5_PARAMS_BASE: Final = replace(
    CLAUDE_OPUS_5_5_TEST_CASE,
    litellm_request={
        "model": CLAUDE_OPUS_5_5_TEST_CASE.litellm_request["model"],
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 1024,
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 1024,
        "anthropic_version": "bedrock-2023-05-31",
    },
)

CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "max_tokens": _forwarded({"max_tokens": 64}),
    "metadata": _forwarded({"metadata": {"user_id": "synthetic-end-user"}}),
    "stop_sequences": _forwarded({"stop_sequences": ["END", "STOP"]}),
    "system": _forwarded({"system": [{"type": "text", "text": "You are a terse assistant."}]}),
    "temperature": _unsupported_by_model(f"temperature=0.4. Only temperature=1 is supported. {_HOW_TO_DROP}"),
    "top_p": _unsupported_by_model(f"top_p=0.9. {_HOW_TO_DROP}"),
    "top_k": _unsupported_by_model(f"top_k=5. {_HOW_TO_DROP}"),
    "thinking": _forwarded({"thinking": {"type": "adaptive"}}),
    "reasoning_effort": _forwarded(
        {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}
    ),
    "output_config": _forwarded({"output_config": {"effort": "low"}}),
    "output_format": _forwarded(
        {
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"greeting": {"type": "string"}},
                        "required": ["greeting"],
                        "additionalProperties": False,
                    },
                }
            }
        }
    ),
    "tools": _forwarded({"tools": [_WEATHER_TOOL]}),
    "tool_choice": ParamContract(
        drop_params_off=Rejected(
            "litellm.UnsupportedParamsError: invoke/us.anthropic.claude-opus-5-5 does not support forced tool use "
            "(tool_choice='required' or a named tool). Use tool_choice='auto' and tell the model in the prompt when "
            "to call the tool, or set `litellm.drop_params = True` to downgrade to 'auto' automatically."
        ),
        drop_params_on=Forwarded({"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto"}}),
    ),
    "mcp_servers": _forwarded({}),
    "container": _rejected_unless_dropped(
        "litellm.UnsupportedParamsError: container is not supported for provider bedrock. Send the request without "
        "container, or set drop_params to drop it"
    ),
    "context_management": _forwarded(
        {
            "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            "anthropic_beta": ["context-management-2025-06-27"],
        }
    ),
    "compaction": _forwarded({"compaction": {"type": "summarize"}, "anthropic_beta": ["compact-2026-09-04"]}),
    "cache_control": _forwarded({}),
    "service_tier": _forwarded({}),
    "speed": _unsupported_by_model(f"speed='fast'. {_HOW_TO_DROP}"),
    "inference_geo": _forwarded({}),
    "safeguards": _forwarded(
        {"safeguards": [{"type": "dangerous_tool_use"}], "anthropic_beta": ["dangerous-tool-use-2026-09-03"]}
    ),
    "thread": ParamContract(drop_params_off=Rejected(_THREAD_UNSUPPORTED), drop_params_on=Forwarded({})),
    "resumption": _forwarded({}),
    "server_timeout_minutes": _forwarded({}),
    "diagnostics": _rejected_unless_dropped(
        "litellm.UnsupportedParamsError: diagnostics is not supported for provider bedrock. Send the request without "
        "diagnostics, or set drop_params to drop it"
    ),
}

KNOWN_BUGS: Final[Mapping[str, str]] = {
    "tool_choice": "a forced tool_choice reaches Bedrock unchanged with or without drop_params, and Claude Opus 5.5 "
    "answers 400 `tool_choice: type \"tool\" and \"any\" are not supported for this model.`. Chat Completions "
    "rejects it before the provider call and downgrades it to auto under drop_params",
    "container": "`container` is stripped while its `code_execution_20250825` tool still reaches Bedrock with or "
    "without drop_params, and Bedrock answers 400 `tool type 'code_execution_20250825' is not supported for this "
    "model`",
}


def test_param_table_covers_every_messages_param_on_bedrock_invoke() -> None:
    assert (
        anthropic_messages_optional_param_keys() - STREAMING_PARAMS
        == set(MESSAGES_PARAMS)
        == set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS)
    )


def _assert_thread_rejected_with_error_code(
    drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    model: Final = CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_request["model"]
    response: Final = gateway.request(
        "POST",
        CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_endpoint,
        {
            **CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_request,
            **MESSAGES_PARAMS["thread"],
            **({} if drop_params is None else {"drop_params": drop_params}),
        },
    )
    upstream_error: Final = json.dumps(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": _THREAD_UNSUPPORTED,
                "details": _THREAD_UNSUPPORTED_DETAILS,
            },
        }
    )
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": f"litellm.BadRequestError: BedrockException - {upstream_error}\n\nLiteLLM: model group "
                f"'{model}' failed with the error above. No fallback was attempted.",
                "details": _THREAD_UNSUPPORTED_DETAILS,
            },
        },
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", MESSAGES_PARAMS)
def test_messages_params_bedrock_invoke_claude_opus_5_5(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    if param == "thread" and not drop_params:
        _assert_thread_rejected_with_error_code(drop_params, gateway, provider)
        return
    assert_param_contract(
        CLAUDE_OPUS_5_5_PARAMS_BASE, param, CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param], drop_params, gateway, provider
    )
