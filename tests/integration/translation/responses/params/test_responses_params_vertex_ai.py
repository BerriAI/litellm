from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Final, get_type_hints

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.responses.bases.vertex_ai import GEMINI_4_ARGON_TEST_CASE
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
_BRIDGE_CANNOT_TRANSLATE: Final = " The Responses API to chat completions bridge cannot translate them."

_BASE_GENERATION_CONFIG: Final = GEMINI_4_ARGON_TEST_CASE.expected_provider_request["generationConfig"]
assert isinstance(_BASE_GENERATION_CONFIG, dict)

_GREETING_SCHEMA: Final[Mapping[str, JsonValue]] = {
    "type": "object",
    "properties": {"greeting": {"type": "string"}},
    "required": ["greeting"],
    "additionalProperties": False,
}
_WEATHER_TOOL_SENT_TO_GEMINI: Final[Mapping[str, JsonValue]] = {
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
_WEATHER_TOOL_IN_RESPONSE: Final[Mapping[str, JsonValue]] = {
    "tools": [
        {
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
    ]
}


_BASE_INPUT: Final = GEMINI_4_ARGON_TEST_CASE.litellm_request["input"]
assert isinstance(_BASE_INPUT, list)
_INPUT_WITHOUT_AN_EARLIER_REPLY: Final[Mapping[str, JsonValue]] = {"input": _BASE_INPUT[:1]}
_PREVIOUS_RESPONSE_NOT_FOUND: Final = Refused(
    {
        "error": {
            "message": "litellm.BadRequestError: Previous response with id 'resp_synthetic_previous_response' not "
            "found. LiteLLM rebuilds this model's conversation from the LiteLLM proxy's spend logs, so the id must be "
            "a response this proxy served and already logged, with a database, `disable_spend_logs` left off, and "
            "`store_prompts_in_spend_logs: true` in general_settings and not turned off in the key's or team's "
            "metadata.\n\nLiteLLM: model group 'vertex_ai/gemini-4-argon' failed with the error above. No fallback "
            "was attempted.",
            "type": "invalid_request_error",
            "param": "previous_response_id",
            "code": "400",
            "provider_specific_fields": {"code": "previous_response_not_found"},
        }
    }
)


@dataclass(frozen=True, slots=True)
class GeminiParamCase:
    contract: ParamContract
    litellm_response: Mapping[str, JsonValue] = field(default_factory=dict)
    litellm_request: Mapping[str, JsonValue] = field(default_factory=dict)


def _generation_config(**settings: JsonValue) -> Mapping[str, JsonValue]:
    return {"generationConfig": {**_BASE_GENERATION_CONFIG, **settings}}


def _translated(
    provider_request: Mapping[str, JsonValue], litellm_response: Mapping[str, JsonValue]
) -> GeminiParamCase:
    forwarded: Final = Forwarded(provider_request)
    return GeminiParamCase(ParamContract(drop_params_off=forwarded, drop_params_on=forwarded), litellm_response)


def _refused(unsupported_param: str, reason: str = "") -> Refused:
    return Refused(
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: vertex_ai does not support parameters: "
                f"['{unsupported_param}'], for model=gemini-4-argon.{reason} To drop these, set "
                "`litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you "
                f"want to use these params dynamically send allowed_openai_params=['{unsupported_param}'] in your "
                "request.\n\nLiteLLM: model group 'vertex_ai/gemini-4-argon' failed with the error above. No "
                "fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        }
    )


def _refused_unless_dropped(unsupported_param: str, reason: str = "") -> GeminiParamCase:
    return GeminiParamCase(
        ParamContract(drop_params_off=_refused(unsupported_param, reason), drop_params_on=Forwarded({}))
    )


GEMINI_4_ARGON_PARAM_CASES: Final[Mapping[str, GeminiParamCase]] = {
    "instructions": _translated(
        {"system_instruction": {"parts": [{"text": "Answer in one short sentence."}]}},
        RESPONSES_PARAMS["instructions"],
    ),
    "max_output_tokens": _translated(_generation_config(max_output_tokens=48), RESPONSES_PARAMS["max_output_tokens"]),
    "metadata": _translated({"labels": {"ticket": "synthetic-ticket"}}, RESPONSES_PARAMS["metadata"]),
    "reasoning": _translated(
        _generation_config(thinkingConfig={"thinkingLevel": "low", "includeThoughts": True}),
        RESPONSES_PARAMS["reasoning"],
    ),
    "store": _translated({}, RESPONSES_PARAMS["store"]),
    "storage_routing": _refused_unless_dropped("storage_routing", _BRIDGE_CANNOT_TRANSLATE),
    "temperature": _translated(_generation_config(temperature=0.4), RESPONSES_PARAMS["temperature"]),
    "text": GeminiParamCase(
        ParamContract(
            drop_params_off=_refused("verbosity"),
            drop_params_on=Forwarded(
                _generation_config(response_mime_type="application/json", response_json_schema=_GREETING_SCHEMA)
            ),
        ),
        RESPONSES_PARAMS["text"],
    ),
    "tool_choice": _translated(
        {
            **_WEATHER_TOOL_SENT_TO_GEMINI,
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowed_function_names": ["get_weather"]}},
        },
        {**_WEATHER_TOOL_IN_RESPONSE, "tool_choice": {"name": "get_weather", "type": "function"}},
    ),
    "tools": _translated(_WEATHER_TOOL_SENT_TO_GEMINI, _WEATHER_TOOL_IN_RESPONSE),
    "top_p": _translated(_generation_config(top_p=0.9), RESPONSES_PARAMS["top_p"]),
    "user": _translated({}, RESPONSES_PARAMS["user"]),
    "safety_identifier": _refused_unless_dropped("safety_identifier"),
    "max_tool_calls": GeminiParamCase(
        ParamContract(
            drop_params_off=_refused("max_tool_calls", _BRIDGE_CANNOT_TRANSLATE),
            drop_params_on=Forwarded(_WEATHER_TOOL_SENT_TO_GEMINI),
        ),
        _WEATHER_TOOL_IN_RESPONSE,
    ),
    "prompt_cache_key": _refused_unless_dropped("prompt_cache_key"),
    "prompt_cache_retention": _refused_unless_dropped("prompt_cache_retention"),
    "prompt_cache_options": _refused_unless_dropped("prompt_cache_options", _BRIDGE_CANNOT_TRANSLATE),
    "moderation": _refused_unless_dropped("moderation", _BRIDGE_CANNOT_TRANSLATE),
    "partial_images": _refused_unless_dropped("partial_images", _BRIDGE_CANNOT_TRANSLATE),
    "context_management": _refused_unless_dropped("context_management"),
    "previous_response_id": GeminiParamCase(
        ParamContract(drop_params_off=_PREVIOUS_RESPONSE_NOT_FOUND, drop_params_on=_PREVIOUS_RESPONSE_NOT_FOUND),
        litellm_request=_INPUT_WITHOUT_AN_EARLIER_REPLY,
    ),
}

_NEVER_REACHES_GEMINI: Final = "Gemini never receives it and the caller gets a 200 with or without drop_params"
KNOWN_BUGS: Final[Mapping[str, str]] = {
    "include": f"`include` is silently ignored, {_NEVER_REACHES_GEMINI}",
    "parallel_tool_calls": f"`parallel_tool_calls=false` is silently ignored, {_NEVER_REACHES_GEMINI}",
    "conversation": f"`conversation` is silently ignored and the response is not attached to it, "
    f"{_NEVER_REACHES_GEMINI}",
    "background": f"`background=true` is silently ignored and the response is returned synchronously, "
    f"{_NEVER_REACHES_GEMINI}",
    "background_options": f"`background_options` is silently ignored, {_NEVER_REACHES_GEMINI}",
    "truncation": f"`truncation` is silently ignored and echoed back, {_NEVER_REACHES_GEMINI}",
    "service_tier": f"`service_tier` is silently ignored, {_NEVER_REACHES_GEMINI}",
    "prompt": f"the stored `prompt` reference is silently ignored, {_NEVER_REACHES_GEMINI}",
    "top_logprobs": "`top_logprobs` is sent as `generationConfig.logprobs` without `responseLogprobs`, and "
    "drop_params=true removes it even though it is otherwise translated",
}


def test_param_cases_cover_every_responses_api_param() -> None:
    assert not set(GEMINI_4_ARGON_PARAM_CASES) & set(KNOWN_BUGS)
    assert (
        set(get_type_hints(ResponsesAPIOptionalRequestParams)) - STREAMING_PARAMS
        <= set(RESPONSES_PARAMS)
        == set(GEMINI_4_ARGON_PARAM_CASES) | set(KNOWN_BUGS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", RESPONSES_PARAMS)
def test_responses_params_gemini_4_argon(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    case: Final = GEMINI_4_ARGON_PARAM_CASES[param]
    assert_param_contract(
        replace(
            GEMINI_4_ARGON_TEST_CASE,
            litellm_request={**GEMINI_4_ARGON_TEST_CASE.litellm_request, **case.litellm_request},
            expected_litellm_response={**GEMINI_4_ARGON_TEST_CASE.expected_litellm_response, **case.litellm_response},
        ),
        param,
        case.contract,
        drop_params,
        gateway,
        provider,
    )
