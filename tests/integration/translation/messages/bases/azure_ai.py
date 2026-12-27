from collections.abc import Mapping
from typing import Final

from integration._support.client import object_value
from integration.translation.case import TranslationTestCase
from integration.translation.messages.templates import MESSAGES_REQUEST, MESSAGES_RESPONSE
from integration.translation.templates.anthropic import ANTHROPIC_MESSAGES_REQUEST, ANTHROPIC_MESSAGES_RESPONSE
from pydantic import JsonValue

CLAUDE_HAIKU_4_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure_ai/claude-haiku-4-5",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "messages": [{"role": "user", "content": "Say hello."}],
    },
    mock_provider_response={
        "model": "claude-haiku-4-5-20251001",
        "id": "msg_011Cg7vB62SdiZVj3M7xJXpr",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 17,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 5,
            "service_tier": "standard",
            "inference_geo": "not_available",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "model": "azure_ai/claude-haiku-4-5",
        "id": "msg_011Cg7vB62SdiZVj3M7xJXpr",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 17,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 5,
            "service_tier": "standard",
            "inference_geo": "not_available",
            "speed": "standard",
        },
        "diagnostics": None,
    },
)

CLAUDE_SONNET_4_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure_ai/claude-sonnet-4-6",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-sonnet-4-6",
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "messages": [{"role": "user", "content": "Say hello."}],
    },
    mock_provider_response={
        "model": "claude-sonnet-4-6",
        "id": "msg_011Cg7vCCFGaPEhwGwoS6VPy",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 18,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 5,
            "service_tier": "standard",
            "inference_geo": "not_available",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "model": "azure_ai/claude-sonnet-4-6",
        "id": "msg_011Cg7vCCFGaPEhwGwoS6VPy",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 18,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 5,
            "service_tier": "standard",
            "inference_geo": "not_available",
            "speed": "standard",
        },
        "diagnostics": None,
    },
)

CLAUDE_SONNET_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure_ai/claude-sonnet-5",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-sonnet-5",
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "messages": [{"role": "user", "content": "Say hello."}],
    },
    mock_provider_response={
        "model": "claude-sonnet-5",
        "id": "msg_011Cfjaxm5HXLX7FBu38pDBJ",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 21,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "model": "azure_ai/claude-sonnet-5",
        "id": "msg_011Cfjaxm5HXLX7FBu38pDBJ",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 21,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
        "diagnostics": None,
    },
)

CLAUDE_OPUS_4_8_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure_ai/claude-opus-4-8",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-opus-4-8",
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "messages": [{"role": "user", "content": "Say hello."}],
    },
    mock_provider_response={
        "model": "claude-opus-4-8",
        "id": "msg_011Cg7vBVpRK6kd1kkYXJXyb",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 21,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "model": "azure_ai/claude-opus-4-8",
        "id": "msg_011Cg7vBVpRK6kd1kkYXJXyb",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 21,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
        "diagnostics": None,
    },
)

CLAUDE_SONNET_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure_ai/claude-sonnet-5-5",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-sonnet-5-5",
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "messages": [{"role": "user", "content": "Say hello."}],
    },
    mock_provider_response={
        "model": "claude-sonnet-5-5",
        "id": "msg_011Cfjay3Wzxnz5vkMFngMey",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 23,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "model": "azure_ai/claude-sonnet-5-5",
        "id": "msg_011Cfjay3Wzxnz5vkMFngMey",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 23,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
        "diagnostics": None,
    },
)

CLAUDE_OPUS_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure_ai/claude-opus-5-5",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-opus-5-5",
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "messages": [{"role": "user", "content": "Say hello."}],
    },
    mock_provider_response={
        "model": "claude-opus-5-5",
        "id": "msg_011CfjayNQ3rbTgxNGMRusPa",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 23,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "model": "azure_ai/claude-opus-5-5",
        "id": "msg_011CfjayNQ3rbTgxNGMRusPa",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 23,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
        "diagnostics": None,
    },
)

CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0: Final = (
    "CAQSqgcKEAgSGAI4AUIIdGhpbmtpbmcSDJhRZ6mJjwWk7Qp33hoMdnwv42chh3ronr/mIjA/ti2oyTG92CZPcqNiCgjiqzwhodkEUejDgKoH"
    "fbOEwwLS6iSCqSKrLMCu9PQAp5gqxwZJ+Z/ZX5JUifYdc1pNfnYmlWpJJoBDLv30nDIpOQq73DNraWtbsW0Wm1ZWdrZAapLtVP4pPFrDlen3"
    "3gj1ZOfbLh/3tM1yfQb3reW/p8c9DMc54gQTlDqVEm0wSuqtmk0epMxueMh9Vu97JxR2SbeG/kU3M22oqt2HqsDXIxC4z8GQfuhJVa4CFvoV"
    "kPLudM9VrYwLzPQ9iOEVvjjw5fYFLf5KOBFI95+z0LHqBopKpPLeQFT9J4jO4h6jsRMkmeCK0GIPKAdvIl6XlFKEC8z1sUi8aIsU216w/8yS"
    "HDQdw6p5pe2jwG9XZqs98xRfELsxn29J7WaxzaWI3YQvMxaLJG0ze1InomeGzBZi46QCqlW7dK0XwnDSNbkcnN/1I4JIJlJhnSVZsbirzgK2"
    "B8EZXaloWxRSRzC4Aw4tJ3/hKw2R966UgQzp8vkr/Ezms3v0cnRjayopPCUHNcuHkuCuww2X69J22HcULSUcvEaQSLlVHxTw2cS4hOjhvXc5"
    "ySJTZPYlKNQhaioYvELPq5ULD/k2hj9JZp+Go/fvIt3F9ysuC5PRnvgN8V357N0L9a79S8lbw2eituEWmjRZzOQujGdVfz+d4NU0v0Btihuc"
    "/am2liAB+hY4JatYsXyRRx/tV9HcV5ZTjh5I8bV5NHC/MsP0dFWM9XmsRcxQ+X/SyNHWvZUaSzYd+oKtv4RLDvanfNdG8kIcSzrSJe6DdqY9"
    "7d6DWU2/mcbIIBZm94Wv40Snxg/CEnaVB3SdK/E4cTmlUfvaRZvaUMWUSk4wPrIA5De3htk7d2AP97fv2QayaS0PlvdnwbAO+kOSmEEvBKq/"
    "yI/0LoSrPCi08CRJ8rO2KNXv5spyCJAfLTG8im6KaeENj0M7+e/BWYVOlZfgqNqaXUu5a2EUlO/0QycPe0NEIZ70SdG54C1zkE9MTjzYoYXM"
    "EFXaawPQ61dheOHClEyEbLlfKSa9IUX19hhht9GD6wJIjAGQ3A+YqS1HIqZEvI7gnkQlk19BWPHs4UCF8JhnTsJQ+KZLTYFO7kfX5shhPYff"
    "DTlrCRGUrArdsM9ooNXDAqgEA6O0xMuX8G2eg13+4tmcZGv407LHLWtreo8fgrBmS1yWMRgB"
)

CLAUDE_HAIKU_5_5_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011Cg37NEs5KS227ncBai4Sg",
    "content": [
        {
            "type": "thinking",
            "thinking": "I should read shop/validation.py to check how it handles zero, negative, and "
            "non-integer quantities before moving to the next file. I'll grab a reasonable line "
            "range since I don't know the exact file length.\n\n",
            "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
        },
        {
            "type": "tool_use",
            "id": "toolu_012CKWjp8JY4UGL1TC5Lj79N",
            "name": "read_file",
            "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            "caller": {"type": "direct"},
        },
    ],
    "usage": {
        "input_tokens": 4,
        "cache_creation_input_tokens": 873,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 220,
        "output_tokens_details": {"thinking_tokens": 120},
        "service_tier": "standard",
        "inference_geo": "global",
    },
}

CLAUDE_HAIKU_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure_ai/claude-haiku-5-5"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-haiku-5-5",
        "messages": MESSAGES_REQUEST["messages"],
        "system": [{"type": "text", "text": MESSAGES_REQUEST["system"]}],
        "tools": MESSAGES_REQUEST["tools"],
        "stream": False,
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **CLAUDE_HAIKU_5_5_RESPONSE_FIELDS,
        "model": "claude-haiku-5-5",
        "usage": {**object_value(CLAUDE_HAIKU_5_5_RESPONSE_FIELDS["usage"]), "speed": "standard"},
    },
    expected_litellm_response={
        **MESSAGES_RESPONSE,
        **CLAUDE_HAIKU_5_5_RESPONSE_FIELDS,
        "model": "azure_ai/claude-haiku-5-5",
        "usage": {**object_value(CLAUDE_HAIKU_5_5_RESPONSE_FIELDS["usage"]), "speed": "standard"},
    },
)

CLAUDE_FABLE_5_1_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011Cg37Nrg7YQTVeZkczeqqj",
    "content": [
        {
            "type": "text",
            "text": "I'll read `shop/validation.py` around `validate_quantity` to see how zero, negative, "
            "and non-integer quantities are handled.",
        },
        {
            "type": "tool_use",
            "id": "toolu_01TCWoDbheT9e18mtVDH3xnQ",
            "name": "read_file",
            "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
            "caller": {"type": "direct"},
        },
    ],
    "usage": {
        "input_tokens": 4,
        "cache_creation_input_tokens": 873,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 143,
        "output_tokens_details": {"thinking_tokens": 0},
        "service_tier": "standard",
        "inference_geo": "not_available",
    },
}

CLAUDE_FABLE_5_1_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure_ai/claude-fable-5-1"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-fable-5-1",
        "messages": MESSAGES_REQUEST["messages"],
        "system": [{"type": "text", "text": MESSAGES_REQUEST["system"]}],
        "tools": MESSAGES_REQUEST["tools"],
        "stream": False,
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **CLAUDE_FABLE_5_1_RESPONSE_FIELDS,
        "model": "claude-fable-5-1",
        "usage": {**object_value(CLAUDE_FABLE_5_1_RESPONSE_FIELDS["usage"]), "speed": "standard"},
    },
    expected_litellm_response={
        **MESSAGES_RESPONSE,
        **CLAUDE_FABLE_5_1_RESPONSE_FIELDS,
        "model": "azure_ai/claude-fable-5-1",
        "usage": {**object_value(CLAUDE_FABLE_5_1_RESPONSE_FIELDS["usage"]), "speed": "standard"},
    },
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS+ggKEAgkGAI4AUIIdGhpbmtpbmcSDLtF/DV7CkacQtZBghoMA5HDs2rk3behnCnCIjBPjQhaACh1tz6DfB5Yn8LyrGcpT6WousMoLkx1"
    "s2JOp34/XtVr4PBqJiypT9DpnD8qlwhIb9YfRtTom9zUeX/EP8xA5CT3HRp/1gZ4ciqDJdtFkTgHDy+ziLrbc6R7NEfmJno+SnxXy0viaADu"
    "o7gc1zIIAdGpazotdyQlteYDw8bBpfSlQ/NFN75DuUjLvavgGxJ9mmc05LntrfbSF9lQhcVczZH/oS8Smzua51YaQNh47ZUUCgTks1Xlndph"
    "R/zaWXBMV/p2eolZVoPBFRw+BMVxhU7W/5PYpJLtJsvLfiWGxlSTe7Oqy26zVDhK5JSgLjVCtjMCXGw4LESkJpfnsgMNApdJW2UBvY8mB86O"
    "fo3479GPLeo+sPsWShe18nIbSLgFl3qJbEXcNCebdK9Yfiw7aC0meXs6DWdss+BzeHFMQYF2demqRNb2YcRACjoKDtFt4egJ/gR2BEayaoc2"
    "waOLHQdIg7DCg5FPu/hOhpTw5QhTsmb8qa9StZi4FA9cXyGhEY5rC/9+bJVir1VtVFXbTnYID6+HdDG/E86VqDecYeF7Y14RAPlhFEmfacSp"
    "sDsrVKs7ZZZMI2jLKnOQYabtXKQgOBpHg5wPlR92ksNWVchQ9nLrV24RrB+csy+XG1aXE7NlPjsSK3AIZzBe+cQWlQE6N5Mvd4fXM9UKo7NK"
    "QWHwxjpiD8QZXxwQHxJyjjlOFbliyECp3Tr5rAawCKg8xwM1KEAY9uRkgryUl7PD8C/2WOTdLB/X5kEAZS/edI9aV1GHbAipV4tOBUG9svow"
    "PX8bkUVI8esaUFNDpovHckIExCXqILMe7hXNv8qoq1PswIplduMfe6xQ6o7OcQw405fo8ntC6uTbDe4b7Cvymqnk/CUpsSgbVl/Yx2adoqPD"
    "k0BxIKC2OjU1LASjFXqOHGVkDzjnXn1M+YgRk7cC6owxxfAiuziC1Ha9f+jRZBHxXQQTInCSL5fdLCdQhRBTSjksBfqbM2zqbeGHlnYdgBQG"
    "tklkt4sPKZIGsEfIDqcathtaFyMkvnEe77d6MSua5Q0RTG0KnJx7ed1i9sXNqG9rPelOGRvQycAXl0AeRQ3E+iauG1fs/NPrSosA2ErJm8KS"
    "G5jghlmuzaRUj+8/F5+6xWukntsTlkS+BDwvovxDwQYb50jrsYHNCHc0zns/fc6Dg38s0Ds3jp3Q5kHtwdCn1GqomHeaCECKyTLkQqSUDQ5s"
    "NV0d2NENT428VApCpEUTVsRE/f0s0MQAEwf5lfAnzN+V0VoiqDPGw1jkb7RcO+Wq0SAOiasxdIy+/UoERlOEBT28RmMMsMpTDTdIYJ7ovaJd"
    "WcKvJ3TssyI3AFSmkW3d/w81TIkw16JT1sU3/wzPRjnUVHUAu61pRzCluEXrCeRsqqp82i5Ue+EFRmbP8vQOsnuC64Y84Vg9DaOSHKog712Y"
    "oxwRDCL/kyJobFGnWoKHsZEYAQ=="
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQS+QcKEQgkGAI4AUIJbmFycmF0aW9uEgz1/JYJssiYXygyCuUaDFdUzuSIutJ3gtykkCIwr36D7x6tqF1eUghfEgnHnmA/0YJpaEAb7hfQ"
    "d+JKRCH27zm/5pkN5v3bhnDKDWIxKpUHnyNqaSdgOr2ZP7RX2UnVhmnCvuotWiORbwviuqA0rYoVgJ48rn/sdwso1DoxCXJm9LDUYvHezkUF"
    "G3yJBf2S1SSahmRnxgza/PzBtnAy6VlHijNgSzjKwNsL9rcQwuSbFmYMGZKbEO382TIgA3vyR7Txd3vBqbpFdUUE5PohU+A/4QSWcIxv/Cb4"
    "R36B5ICAB4hD6eCkSEsFRBkVEUmW3AbLO2dJWVSdHwr6mEED+89U/rc8NC7FWKfvYQJyMPGyrVmMvSPpNlBhhwlmhiAPSoRpdA508Ek6qEi7"
    "dswdZfrDG3BtmnEjo2MiVpLWjgznLE9q8D1Ao6VCBIZcD+DbLzXysitcIAkUOx9y7TtftuaKtjbTbkase1Cxfj23BfsT1+UGMISfMyoKxAMD"
    "uj525yKAPZvwSRoLzwlmEKZiDziJ8y01Tg/P+bu94tlZEFcaHEJcsT+XmEuzrv/rUcIgsuQhd5VHypIkOm32JJejFO9i05DHLGTAmwpntM3P"
    "BawCAgZsceKhD7Pw6kiwVwco20zK4l03gqbwUu7fOj1JvSs4puCvSJlK87PYbFEkh8aWEf0871avelQQ52zJPM+5LjzmNNVF7wxHkFR4h7DF"
    "JCSdJ9KikLQLCGo5vLcQ0wHSsunv1s0SLeDHhEul5v2BaCVlLfGU9jplCJ6CowSLEemJhe/XbKkUB0g7Bg//DaXde6KJdm99oaPSg5nABMHz"
    "D39y4+KgWuvq+wMmXAi+lNID6d8kUeYuOcGyILIcZgoyMKYIMPbY3NPoe6Y9dTWEMpp2j05umXNswIQ1e7RVOFgdAxe7wbG6DaKPbUa1XFXh"
    "JVcMPeYrtGI0lnwbzAVzJaGn+hBwn5l4mGknypfazkoWcCoZih9RuQbvuIKT25EuZAqROgRSKIawQ5MuAzOZAFgHMVfCqXcWXVIvCLTxoXCD"
    "gvmwd0vknHMCNOJBHyc6CF684JHsRjBOBaXMePWzbewRXUtTgti7aRWuSb3jzRIxmxzw5wN7exOPrhtbOShYxFsx2BiODN+YQFTuQZaeLgqp"
    "CvUDGhMnpVT4G2qwpz0AEGl9B66OAeGpHFZvdzjQbFia4NedFzWrTjgZmB29vmF4wJOrOvXIsjIELDur40rGRJ5UZepjFI+EaBa5atFC/aOr"
    "VVd/kew/vSKaVqzobkaomEaQhyyDPO4t0IjZqBElCuEbXATu7m+uLUPFL8sV8WAUhEEYAQ=="
)


CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure_ai/claude-sonnet-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-sonnet-5-6",
        "messages": [
            {
                "role": "user",
                "content": "The checkout rejects quantities of zero. Find the validation code and its tests.",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will locate the quantity validation and its tests."},
                    {
                        "type": "tool_use",
                        "id": "toolu_synthetic_search_01",
                        "name": "search_files",
                        "input": {"query": "quantity", "paths": ["shop/", "tests/"]},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_synthetic_search_01",
                        "content": '{"matches": [{"path": "shop/validation.py", "line": 18, "text": "def validate_quantity(quantity):"}, {"path": "tests/test_validation.py", "line": 7, "text": "def test_zero_quantity():"}]}',
                    },
                    {
                        "type": "text",
                        "text": "Read the validation file first so we can understand how zero and negative quantities are handled.",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    },
                ],
            },
        ],
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the messages client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
        "stream": False,
        "tools": [
            {
                "name": "search_files",
                "description": "Search source and test files for a literal term.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query", "paths"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_file",
                "description": "Read a range of lines from a project file.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            },
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-6",
        "id": "msg_011CiSSsELcPg63WvP3sJJww",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to read the validation file first, as the user asked. I'll also explain which file I need next before calling the tool. Zero, negative, and non-integer quantities are the edge cases I need to keep in mind when choosing that next file.\n\nNow I'm reading lines 1 to 60 of the validation file, since the function starts at line 18.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading `validate_quantity` in `shop/validation.py` (line 18) to see how it handles zero, negatives, non-integers and `bool` values, since `bool` subclasses `int`.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01ArANwoU8s1fDxo9WfaRLh9",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 367,
            "output_tokens_details": {"thinking_tokens": 156},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **MESSAGES_RESPONSE,
        "id": "msg_011CiSSsELcPg63WvP3sJJww",
        "model": "azure_ai/claude-sonnet-5-6",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to read the validation file first, as the user asked. I'll also explain which file I need next before calling the tool. Zero, negative, and non-integer quantities are the edge cases I need to keep in mind when choosing that next file.\n\nNow I'm reading lines 1 to 60 of the validation file, since the function starts at line 18.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading `validate_quantity` in `shop/validation.py` (line 18) to see how it handles zero, negatives, non-integers and `bool` values, since `bool` subclasses `int`.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01ArANwoU8s1fDxo9WfaRLh9",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 367,
            "output_tokens_details": {"thinking_tokens": 156},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS9gYKEAgkGAI4AUIIdGhpbmtpbmcSDNsVZqLJ0SMm7HgZ0xoMGjcq0FVm+PB4poZUIjAJXjccHC8sYNfEGWf7yqMK6tpwiWxgqfwNXKvQ"
    "eaXJnWi+HehKRy3IGDWSCeTBVUAqkwaa0sNwyMVVpwczlV/5B+2gb8+//Q02t23+P9f3TZwDYrDCQQcOK58DlSHeM+9/yqx1bL0MQlL4jabG"
    "rWnrZLK20nLKKmFvJCurGMmOq/y1VEhWzLnCHw1cIk/UzFNbrPWT4A+HqGlvRa2JcFYOTwRktaz3Rwx4vlh0lFWE8XWClEwMiBmSYJp3qpOy"
    "tasVh/GlGH3DTJw9VW3Xq0DzTRpkIshkt6xA3k2vc8vfpfuo6fWpIBqt0gL+SQEukOiMN8YxZBXTMxMJ9EcN9x03Af7+9yewlXIYtQjUAfNB"
    "j8g5e08cRXHP6HMvjP7guXmnztKE2xrEm/oONjuzugpuTlJXggnvMZ5ea15i44wkgXN98vX8YR8ShoppgrwGs3E8dA95Ig72iRUL9PmwTtyP"
    "M3m9kiHt5fVJWiYhg9JmW9awsuToHx5warW8KF7fKYmHRx/drQrN3085q1zsmqhvngyvVKZpCDYOIJKRjaDCzNclN33qDH2fNU8Jo/wKYqS5"
    "CWtweZi3zKSyJSpdhVRlnH+J/2UJRA+NMBYvF1PzDtCI2uWxRtQFCOYxGW20zQU4X2KNsbYPsI0VSp/IsaOkemhI8jiWLT0iOqj65cNMt/2A"
    "vjAl9N2lRbX95OfLOZtZ1twkJ9IOZs+slPIbLXWrmsE9QR1eQfk3SgGH1Hdx8CPD9Ob0FQp0mGcTLTTNYbz9/q7Vd8qb6jy7LUjMGaTYibin"
    "SWVB3G689YbvOOTaHFBS/emOGQAfwndODelAruq7ZrRzQdEeYnjxjOUY0yDrVYIJ640trX+r0yg8668S4hDyP23pownU9pIxJqZwwI+J8ZHx"
    "aHiQhw/ZDgqg8G8+CTsAJ/XLhay1pZRTAe/w6L/dCUAjA3UC7HlHncvenb9Dv+0z0I+FyQhmzQQy1L41RlA9AH1G3M3vrH2CaVTfflgNN+Yt"
    "ix485ZZQFrxRZeWrp34ppxoWDA2S0SIK2Bm+NS6jAUCt4l2YbJXEPOD6onXRldHNWlI5KToN+CDvPl/sBNEjP3GoVdckkI7b9/Rxoazu5bw+"
    "GAE="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQSxAkKEQgkGAI4AUIJbmFycmF0aW9uEgyJNzB6h1NIFZ2wIqEaDN3T2jh6U2nQD/0OMSIw6hhmM34zC6CN7e4wCh3op1az5KquZe4mE/Xn"
    "gifhBAH4p9/yH8HTdaC1G9sxVR/NKuAItfAz5bruWuLKm52094xX9wZpBXusNsE/xfEXIf7fs1MVUVCy/NwakG4LB2W5DU2m5MsPkJgs4v5A"
    "JbTvJ8UDuU2922TQe9Ts9mhCs5TqQVBm7xBZw+RlWvYBaK16xWCEP2GuRYrhyzXXZJmL0fpi/ZLfAdanr+c7eOGL3h283/qXf71rhANECPYI"
    "p6hU8sVzmntPmJWQU7k/qp8+OksVzIeOGyYvtPpldtLJH3yckKwcM/Wl4PhOAgaD59Ngmk0XHt+f2+6JPAsBYr8Hj5EP8sVsLMR7HOTKLaRq"
    "WZDucmZZ2b5PcwO7RmrpVM6NYmkX+im4X+KaLfvnp3VYPTTgxxsmOCHCsLjbco2L345U/nam7RfHneSbJo/EJRNhg/XhhibwGNKfviyqboLk"
    "BMe5Xl69+xFhFZh7E6jLn4SEXWK4k9+JQwgZqnx+44Xfi1ilWGb4rhmYq+D4oN9uCDghas0sf2/PfWmx7avl4/SpPOpwhfacWrLVNiwN07UD"
    "kboYaErlCTSGkQi5mzHymUmkmrg075tHKwO6MEkTzLbFlRh5HbR3Uwwp9mbcS8uGwwTy/xPs/BCjxMe3sL864fhsn9fqH/BHJVmvKy3Ryl3o"
    "vvxDlA5Z38dZr4wp+Rp2H9wAy/yMrL/buXb5Z7917SSNkT8pZ7JBohf6z3n7O8M7Ur+khCJY0CYDJR2wZLDoecGrlcgkyZ/n5i7l2uOyGH+i"
    "OhTSjt6J1NCHJQwyhAVw9vZSLXevCmKkV8S83TPqdvCvQxyVqEtVyQOFo5QCKhW5DX9TMCLef0vulow40sj2rkZdUlp4WQ6uzxdXdJJbxD0K"
    "l8xuuLWN3lVsW5YqK6AfFR1xDdlvV2/fge+mESqLCH+gPeWAAdEgRFF/p3GXdDJlP+Z9EsM5F4kUcThrORt8e+P4S3y398gyfrWo/aNGFHcw"
    "dUlBXmPjqg+iY/zHFzAtyNG1lJnVERLZY5lAIKaVu/spcta7qSp/vOnkdmV6k5C8eU8CM7QgRcfKWi6J3CXdp5S4MOG/GMIn+Ewtf4InHDf0"
    "lYKBNA3vMHsTg0GAJ8sqp1EesL8Lbdclu1P5cuH3PfT8hwOi0ojy2pc9gannJEAxHUusbOHMNLPZANyotaj+yv6BKV58Kg0+IL7VH/HDBJhP"
    "7IvpMn9IKPmFC31Db1Hcg9K5ZkjUNiuZdYyioTUgGgegytBJnUceqbTuLyolykvJj59NeH6h8Yw6v8Aiw8TLDbLwLGtp5vw1r5+uApvuA57d"
    "FlMJ9NiOgtjexJKwN30y0PB3q9CCKckibp/kv4txL/0ETDl0qClIC07+Ad31JnHGjy7lk2yeHehmPF8g4iXjNh0tcMhBP/vB09Q2eGIVxzwK"
    "6AuK7EHcRc1+pZHznhSZjyvTdWZsLMNjiBGiOyD6gi7CUter9zwxo/a0UwVScJQhB9D1xYGP3f64GHQY2i9DUsvm0d8bAcNUe71PizsjiCdo"
    "XImf+bFUAsYt5BgB"
)


CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure_ai/claude-opus-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-opus-5-6",
        "messages": [
            {
                "role": "user",
                "content": "The checkout rejects quantities of zero. Find the validation code and its tests.",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will locate the quantity validation and its tests."},
                    {
                        "type": "tool_use",
                        "id": "toolu_synthetic_search_01",
                        "name": "search_files",
                        "input": {"query": "quantity", "paths": ["shop/", "tests/"]},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_synthetic_search_01",
                        "content": '{"matches": [{"path": "shop/validation.py", "line": 18, "text": "def validate_quantity(quantity):"}, {"path": "tests/test_validation.py", "line": 7, "text": "def test_zero_quantity():"}]}',
                    },
                    {
                        "type": "text",
                        "text": "Read the validation file first so we can understand how zero and negative quantities are handled.",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    },
                ],
            },
        ],
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the messages client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
        "stream": False,
        "tools": [
            {
                "name": "search_files",
                "description": "Search source and test files for a literal term.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query", "paths"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_file",
                "description": "Read a range of lines from a project file.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            },
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-6",
        "id": "msg_011CiSSrwowiiYEQxGcWyE1f",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to open the validation file first, since that's what the user asked for. After that I'll look at how it handles zero, negative, and non-integer inputs.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading shop/validation.py next to see how validate_quantity handles zero, negative, and non-integer inputs.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01UCfBLUaamewatV5SGXsQ54",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 357,
            "output_tokens_details": {"thinking_tokens": 67},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **MESSAGES_RESPONSE,
        "id": "msg_011CiSSrwowiiYEQxGcWyE1f",
        "model": "azure_ai/claude-opus-5-6",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to open the validation file first, since that's what the user asked for. After that I'll look at how it handles zero, negative, and non-integer inputs.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading shop/validation.py next to see how validate_quantity handles zero, negative, and non-integer inputs.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01UCfBLUaamewatV5SGXsQ54",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 357,
            "output_tokens_details": {"thinking_tokens": 67},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0: Final = (
    "CAQS1gcKEAgkGAI4AUIIdGhpbmtpbmcSDOTA/oKoW7rXZsyechoMvqvDE34tHMLGiut5IjCzWMxdhTkT9LXeNElb5Gv0cRep2409ugcJaxy1"
    "0Vm+Oqiv04PMYpIjc1lzzZUvjzIq8wYy0X9XpCkIycbcCpOZnA7qsIV1dlQHR3kMpjTdAQS5iFHYemm8KPIYMLYGJmiWL660fI0F8sGXjPYt"
    "EC6Buf2WujxRBGpb7EmFY4/pGUv9T/gKW6B749hkefCiAzm7jmp2YLFfjF/nbra6mVXs2j1/xGQXbI82fgzHaNMvD40i/4eA/8UGXHgOYTA7"
    "Gczpnv4xAKSoHLN0c7PElem1wwp9ywzp0ZbPG1KYMfu7159qGusXsNBAwclgbzxyCYOy98QJyqmJKTG0sS6IINGJ6Uih5xRnCm9a1aLUNHaa"
    "QUcuYCmC2E+NhTwqV0hZ05gYXDv559uAYkH5uQTYfS+rC+xEDOu0Y3zsNs07+agAbR6JIHLqZ9AWigA9fnaEj5QozeI5SmbSnEBK1uiiQ4q2"
    "kYHxTmAmk99RalYmuGzzJ3PnAutndFnflT5eBizFyHzptB7tFKn2GOjjtk5qQRgo0u8GWNtjN4oypC5DaPUgFGPyKgJwpg3H6BrT8kPojWaa"
    "p4gxern+plMul5jigm8O/D/Us29dNfdbkF+skF5v6129OEijmjQASRsYK7n6gwA8ojCqpoWAIV2WgzLfMN4N2kqEN2JF5Klzl+j2VD6KUS0b"
    "2+MoO2fVtOtTVPMX/gMzgjw20O2etF9eHLWRPteOyO2EeB4LMMfaPv4rdT1BQyaR/zvNkjQMTNonqC+O63xgRCi0pjNjikFzxDoUwIK8bREJ"
    "3MdtESFNLHqDu6ELtXx0PjmEia9awyvjMpFxfYgsW9k+UY81tvl3QMePmXaakwJgp7aia4qlG1hZHVdiKl1lF42gCEr60K4kdlsl6uwJS68C"
    "2pglEAGHq0MF2kRNKihjzRZ11d1X3RurxFub4AldXgtp6tXESFJkpdZeOpmg+bceQ7ib5h+LME/+NG9bpHOyxsc8Vo7qdbqR2SfZ+eri38Fh"
    "fvYwrXxwz8cBj4TKn54tdGvws904/Jrw0t8xaMJildHvqU241UMoOVKocKlCgkGGwzl6bplstSuiTQtyg9kKHPNr/ALbNKuEKTfQKSpEWBG3"
    "Us9vrmroqOhHpIKjX74z+0qogThO8fOMs7B9ysaCNrKC/vpLgPfIo/pXnf+LKDHbyOa2hMtI0Qb33Af84va6hUAtiaQbp0c3L+TvbQsX5q4B"
    "cnfXPPUYG8iCJ/0ebfAlGAE="
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1: Final = (
    "CAQSvgcKEQgkGAI4AUIJbmFycmF0aW9uEgw9z2eC3eyp7XJJbzMaDJG9GsL+OpmeRljAkyIwDtIp1Ks5da5Tf7mdk3mjDbEYEwTZQLs9tm8X"
    "9Ce1nqlPeaRtBOM2A8M2T+bOC9kPKtoGZh/dROctSd/18y7dwSznIVGKhQ3aCnVaXYU13xuZy6dhA9VzvwQDZX4a4t6DS8lu2ZwdlUoWxttV"
    "nfp8ZOQ1xXt79om26racIgCwctfxJ9HYgb2Y3lacmI9PmiP61012tdFmO7YwqjEhYlHmwOTw7LNH5SMvEGC2l4vTOU3lrdgvhoWd/K2XfwNd"
    "l9o5dsrC8gjJhrqW5WI4HXMuW8SScI8V9gCXAnRBh/TaTZiycF1n3iFIy3+EEHCB/XGlzi//S+2NTFEV3EIrgBDC/QxZKZ8imNzZ5o4mcYX1"
    "SuCt68XlRLAtlK7rjoGMjqXJyDFltqxTe/XGG9kfAFXrMXN1Hd+5CYP9F6FurJ88cfG8rwGf1+ksTOilMwaaafgkkea06n7kRA3AwI/P6N+t"
    "yfy4tyDMQBy5wnO1EpQCJoI5qjzFWq8qXxmu5YHRL8uCo8i8NWoJPxbMRuvqqLJivERH0HfD5vcP7GlagBOO9lsfpZZc0K+cnLE6FyxM4ewa"
    "2Q2n5rX3SzycR1pVb4Crcgaxf0EN02daTgVulEKbtgYX8pYogwRgRVIwWLWE/8ijrNMQo2qQhn1ef74uzg2WkIBPQBUj5VRKzifzWnq0z/Xv"
    "iNi/CqnX7BUKhChVC+3OtqqKOKteDwEyPd/BA63e6u0aaXWMXUOIBNuO+GLAnZAQvVD5r989h1h8Te9FODfgp/bid9KuakCrJu6D5WG3wDdy"
    "LNFjUOVQJejW7sv6qnOoC4LAl4pjnztXHCkKOGBnRXyZzewUgMxRahsmtN/mEJRuVzR1gUiZikbJ7LYRVdoywYGBOwMKHGWjeTewaIQIlIgX"
    "pBt7vV3B+5hs1rJ+zwfqiFzA5wEjwyg/fW7L9C36Ff1B0pGyOCziy9Yj4pEFFrAFJFAY+77gLr/qN0SudwfvTYJyz6lSZVWjktFwo2VGsXNw"
    "uhvZbo7lGuP6H14bvNtdvlekuqirzT+TT2FnD94Qv51HY6hixAc6WAHbIm8VgpH3CbHpa9fJO/ZmLhLFMG3BPckLX37qy4N4wzQ4rjTfVnM6"
    "kN27iSTPCXTj/UWECOy7UwJcFp1V7LLxH/uw6K30uQyszEF0OdH/Fe6ZQm6cx0+5og9QVvwVYXVgOmG0hCMJ8OpfnED0yoEoGAE="
)


CLAUDE_FABLE_5_2_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure_ai/claude-fable-5-2"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-fable-5-2",
        "messages": [
            {
                "role": "user",
                "content": "The checkout rejects quantities of zero. Find the validation code and its tests.",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will locate the quantity validation and its tests."},
                    {
                        "type": "tool_use",
                        "id": "toolu_synthetic_search_01",
                        "name": "search_files",
                        "input": {"query": "quantity", "paths": ["shop/", "tests/"]},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_synthetic_search_01",
                        "content": '{"matches": [{"path": "shop/validation.py", "line": 18, "text": "def validate_quantity(quantity):"}, {"path": "tests/test_validation.py", "line": 7, "text": "def test_zero_quantity():"}]}',
                    },
                    {
                        "type": "text",
                        "text": "Read the validation file first so we can understand how zero and negative quantities are handled.",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    },
                ],
            },
        ],
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the messages client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
        "stream": False,
        "tools": [
            {
                "name": "search_files",
                "description": "Search source and test files for a literal term.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query", "paths"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_file",
                "description": "Read a range of lines from a project file.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            },
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-2",
        "id": "msg_011CiSSrgh6nGzRBjmtr6JTd",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation module first, so I'll open shop/validation.py and look at the function around line 18, starting with lines 1 to 60. The user asked for that file first, so I'll leave the tests for later.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading shop/validation.py from the top, since validate_quantity at line 18 depends on its imports and helpers, and I'll check how it handles zero, negative and non-integer quantities.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01DjBPgiQ7JgjPCtqbk1bKyH",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 284,
            "output_tokens_details": {"thinking_tokens": 104},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **MESSAGES_RESPONSE,
        "id": "msg_011CiSSrgh6nGzRBjmtr6JTd",
        "model": "azure_ai/claude-fable-5-2",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation module first, so I'll open shop/validation.py and look at the function around line 18, starting with lines 1 to 60. The user asked for that file first, so I'll leave the tests for later.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading shop/validation.py from the top, since validate_quantity at line 18 depends on its imports and helpers, and I'll check how it handles zero, negative and non-integer quantities.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01DjBPgiQ7JgjPCtqbk1bKyH",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 284,
            "output_tokens_details": {"thinking_tokens": 104},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
)
