from collections.abc import Mapping
from dataclasses import replace
from typing import Final
from unittest.mock import ANY

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.bases.vertex_ai import GEMINI_4_ARGON_TEST_CASE
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    RejectedBecause,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from pydantic import JsonValue

GEMINI_4_ARGON_PARAMS_BASE: Final = replace(
    GEMINI_4_ARGON_TEST_CASE,
    litellm_request={
        "model": "vertex_ai/gemini-4-argon",
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "contents": [{"role": "user", "parts": [{"text": "Say hello."}]}],
        "system_instruction": {"parts": [{"text": "You are a terse assistant."}]},
    },
    mock_provider_response={
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello."}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 48,
            "candidatesTokenCount": 3,
            "totalTokenCount": 51,
            "trafficType": "ON_DEMAND",
        },
        "modelVersion": "gemini-4-argon",
        "responseId": "synthetic-response",
    },
    expected_litellm_response={
        "id": "synthetic-response",
        "created": ANY,
        "model": "vertex_ai/gemini-4-argon",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {"content": "Hello.", "role": "assistant", "images": [], "thinking_blocks": []},
                "provider_specific_fields": {"native_finish_reason": "STOP"},
            }
        ],
        "usage": {
            "completion_tokens": 3,
            "prompt_tokens": 48,
            "total_tokens": 51,
            "completion_tokens_details": {"text_tokens": 3},
            "prompt_tokens_details": {},
        },
        "vertex_ai_grounding_metadata": [],
        "vertex_ai_url_context_metadata": [],
        "vertex_ai_safety_results": [],
        "vertex_ai_citation_metadata": [],
        "service_tier": "default",
    },
)

FLEX_TIER_BASE: Final = replace(
    GEMINI_4_ARGON_PARAMS_BASE,
    expected_provider_headers={
        **GEMINI_4_ARGON_PARAMS_BASE.expected_provider_headers,
        "x-vertex-ai-llm-shared-request-type": "flex",
    },
)


def _translated(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _generation_config(**fields: JsonValue) -> ParamContract:
    return _translated({"generationConfig": fields})


def _rejected_unless_dropped(param: str, remaining: Mapping[str, JsonValue] | None = None) -> ParamContract:
    return ParamContract(
        drop_params_off=RejectedBecause(
            f"vertex_ai does not support parameters: {[param]}, for model=gemini-4-argon. To drop these, set "
            "`litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to "
            f"use these params dynamically send allowed_openai_params={[param]} in your request."
        ),
        drop_params_on=Forwarded(remaining or {}),
    )


def _forwarded_unless_dropped(
    provider_request: Mapping[str, JsonValue], remaining: Mapping[str, JsonValue] | None = None
) -> ParamContract:
    return ParamContract(drop_params_off=Forwarded(provider_request), drop_params_on=Forwarded(remaining or {}))


_WEATHER_TOOLS: Final[Mapping[str, JsonValue]] = {
    "tools": [
        {
            "function_declarations": [
                {
                    "name": "get_weather",
                    "description": "Look up the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ]
        }
    ]
}

GEMINI_4_ARGON_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "temperature": _generation_config(temperature=0.4),
    "top_p": _generation_config(top_p=0.9),
    "n": _generation_config(candidate_count=2),
    "stop": _generation_config(stop_sequences=["END", "STOP"]),
    "max_tokens": _generation_config(max_output_tokens=64),
    "max_completion_tokens": _generation_config(max_output_tokens=64),
    "presence_penalty": _rejected_unless_dropped("presence_penalty"),
    "frequency_penalty": _rejected_unless_dropped("frequency_penalty"),
    "logit_bias": _rejected_unless_dropped("logit_bias"),
    "logprobs": _forwarded_unless_dropped({"generationConfig": {"responseLogprobs": True}}),
    "top_logprobs": _forwarded_unless_dropped({"generationConfig": {"responseLogprobs": True, "logprobs": 3}}),
    "seed": _generation_config(seed=7),
    "user": _rejected_unless_dropped("user"),
    "safety_identifier": _rejected_unless_dropped("safety_identifier"),
    "metadata": _translated({"labels": {"ticket": "synthetic-ticket"}}),
    "store": _rejected_unless_dropped("store"),
    "service_tier": _forwarded_unless_dropped({}),
    "prompt_cache_key": _rejected_unless_dropped("prompt_cache_key"),
    "prompt_cache_retention": _rejected_unless_dropped("prompt_cache_retention"),
    "reasoning_effort": _generation_config(thinkingConfig={"thinkingLevel": "low", "includeThoughts": True}),
    "verbosity": _rejected_unless_dropped("verbosity"),
    "response_format": _generation_config(
        response_mime_type="application/json",
        response_json_schema={
            "type": "object",
            "properties": {"greeting": {"type": "string"}},
            "required": ["greeting"],
            "additionalProperties": False,
        },
    ),
    "tools": _translated(_WEATHER_TOOLS),
    "tool_choice": _translated(
        {
            **_WEATHER_TOOLS,
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowed_function_names": ["get_weather"]}},
        }
    ),
    "parallel_tool_calls": _rejected_unless_dropped("parallel_tool_calls", _WEATHER_TOOLS),
    "functions": _translated(_WEATHER_TOOLS),
    "function_call": _rejected_unless_dropped("function_call", _WEATHER_TOOLS),
    "modalities": _generation_config(responseModalities=["TEXT"]),
    "audio": _forwarded_unless_dropped(
        {
            "generationConfig": {
                "responseModalities": ["TEXT", "AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
            }
        },
        {"generationConfig": {"responseModalities": ["TEXT"]}},
    ),
    "prediction": _rejected_unless_dropped("prediction"),
    "web_search_options": _translated({"tools": [{"googleSearch": {}}]}),
    "include_server_side_tool_invocations": _translated({"toolConfig": {"includeServerSideToolInvocations": True}}),
    "thinking": _generation_config(thinkingConfig={"includeThoughts": True}),
}

SILENTLY_DROPPED: Final = {
    "user": "Gemini never receives `user` and the caller gets a 200 with drop_params off",
    "parallel_tool_calls": "Gemini never receives `parallel_tool_calls: false` and the caller gets a 200 with "
    "drop_params off, so the model can still call tools in parallel",
}

SENT_DESPITE_DROP_PARAMS: Final = {
    "service_tier": "Vertex answers 400 to the flex tier on gemini-4-argon, and drop_params does not remove it",
    "audio": "gemini-4-argon only outputs text and Vertex answers 400 to audio output, and drop_params does not "
    "remove it",
}


def _base(param: str, drop_params: bool | None) -> TranslationTestCase:
    return FLEX_TIER_BASE if param == "service_tier" and not drop_params else GEMINI_4_ARGON_PARAMS_BASE


def test_vertex_gemini_contracts_cover_every_shared_param() -> None:
    assert set(GEMINI_4_ARGON_PARAM_CONTRACTS) == set(CHAT_COMPLETIONS_PARAMS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", GEMINI_4_ARGON_PARAM_CONTRACTS)
def test_chat_completions_params_vertex_gemini(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    known_bugs: Final = SENT_DESPITE_DROP_PARAMS if drop_params else SILENTLY_DROPPED
    if param in known_bugs:
        pytest.skip(f"BUG: {known_bugs[param]}")
    assert_param_contract(
        _base(param, drop_params),
        "vertex_ai",
        param,
        GEMINI_4_ARGON_PARAM_CONTRACTS[param],
        drop_params,
        gateway,
        provider,
    )
