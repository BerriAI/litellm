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
    "CAQSoAYKEAgkGAI4AUIIdGhpbmtpbmcSDGti5/8PUHfT6HuboBoMzsjPWZQgP6B39OU4IjDq+uaeevI4Z6lCFibZ7wYUS7LqiU8E"
    "+wWJt0XNp9E02J42TLf+gq+dLS4hzjQ2FbMqvQXtT6o9Q48ZHC9wfXYc+5GQQTBh2k6vLLBoM1RUzkLo2ZywhsLYP6yj9+qEXLaM"
    "ssp5frKWrTLNtJ44YlyH0eB0v1DrVgp33x97DFpM5qiBBblyPQJiihRMd/KodbKyae+5yGbRudEoRiJUzAfopwvU3f7ss1F9oBlI"
    "YSB1MtlmNa8SwNlVwQ18hZ1kQr8e5GTi0tE1gQhzEhX4skBG0ZnHrWdXsDaVjVcc0gKFe5jB+ROsPuXS5YI1cZvji6TdSmsFueX1"
    "PvvARG5Jg524Xbmpo8E5uGMlbVV/fiYII6BO03llon7L8xI83ikv2QmjkPwJuPwqp0qOT6E9IX47OEAbxtATKF2A0SfInO7PL/20"
    "0KWN4OUOk963LLNFR5LdOgZ0co8PlaLxI5JbBsP57di9ED7/gZxql8Kc9pN1yZBlRXtB0LHuANNyxdzKelTV6oOP4ST3O45dzRnC"
    "MAZCBnXKW6pYGtWbXcgsigIjzSgD0GvXBWfBiL2xk4XYE9XLvtlBoWXBzHWvSAv/60wDmjbGC2yMzLYm18BY4iXOwH5QHDKtapqK"
    "FO9k68AUXvaAzkdJOmXeup19IY4xwq97aj7wFhhSfpJ2oBVzRojsBcQwpONLjoYu2ot84jIpPBBSR7Qzsz0EtrNRZwaIJgaEHFgv"
    "MwJmg9DcoI6cOYD90zOlqeEI7W0AjiEOenz7PjRvHpaPcN7riH9LywpjSsCxe68u6eQ6z1f+B/4CR26loJYxymt9aRqbgOMKvKKf"
    "SEkJL67itkzTs4n9ju84CXM65M1X7Q4xjneJpnMn/24aj9f5vVw8TufM5s3oMlhs1SUQSSVeTV1FQI+Vt6yRrE1wNRhvFxepg7EQ"
    "ldFyDOCxeeHaU2323H4CdNIaX89dEF9S/qZsDn+TF2sQiNOxDxNC/2bXMqCXwH440kSnxau/SRgB"
)

CLAUDE_SONNET_5_6_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011CiJr5yUfJVdTjiJVZmwsm",
    "content": [
        {
            "type": "thinking",
            "thinking": "I'm reading the validation file first, starting around line 18 and "
            "going through the whole reasonable range. The tests file doesn't depend "
            "on this, and the user only asked about validation, so I'll leave it "
            "alone and explain which file is needed.\n"
            "\n",
            "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
        },
        {
            "type": "text",
            "text": "I need `shop/validation.py`, where `validate_quantity` is defined, to see "
            "how it treats zero, negative and non-integer values.",
        },
        {
            "type": "tool_use",
            "id": "toolu_01G8dwjBR9TxzHEdU9YfiTgh",
            "name": "read_file",
            "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            "caller": {"type": "direct"},
        },
    ],
    "usage": {
        "input_tokens": 4,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 872,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 196,
        "output_tokens_details": {"thinking_tokens": 53},
        "service_tier": "standard",
        "inference_geo": "global",
        "speed": "standard",
    },
}

CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure_ai/claude-sonnet-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "x-api-key": "synthetic-azure-ai-key",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-sonnet-5-6",
        "messages": MESSAGES_REQUEST["messages"],
        "system": [{"type": "text", "text": MESSAGES_REQUEST["system"]}],
        "tools": MESSAGES_REQUEST["tools"],
        "stream": False,
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **CLAUDE_SONNET_5_6_RESPONSE_FIELDS,
        "model": "claude-sonnet-5-6",
    },
    expected_litellm_response={
        **MESSAGES_RESPONSE,
        **CLAUDE_SONNET_5_6_RESPONSE_FIELDS,
        "model": "azure_ai/claude-sonnet-5-6",
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS2AYKEAgkGAI4AUIIdGhpbmtpbmcSDPI4XTA1E/324nx7lBoMoVNg+uRDOtFH7iNbIjCu/IKSLnYDtusUqD4tgSow3dMt9jC6"
    "FEppAmtkkcZxHsXijFrutV4uwA7Oe5ZjGo8q9QUQmiQUs+9Qi4CeoBLJ4Ln8N4+e/yt9c41388HzDs05xC0KTebZnO2SQhZ/l+li"
    "o/UEKUuvQU4ad8xUZUy9fKkFJJp70X8l6r/jwOgU1c7rxhCtCr2+qYV/SvSl3GcoPasY7iVYABBB6tua5U0fMP5mtyL5cAcZTYPq"
    "c1uezSNLc+BnkNyeBOPrpGrt88rHsd00qCSDSEJ95ZNKtxR2UvUpSy6mADAySY5Zc3QMaM+08/FwBOB93ZCH8qui7TQLrQxK7Aa0"
    "CTK2R4wAXn5ITm6mz8OJZU+U1JArJdbVgfKMVstz+GA767JelGeD/9Pj9AgrixtvA767sPPUoFMDwxOEKrTseTWU20fPXGqe6XP/"
    "VoFiod5JnH/Bwy2A7SbWsdG7nRSwKK+vujoAmFNQbuS7qjyn6bzRUKVBT/6cia/mXkbKdpKAtFZP1nSatRWw1jbLtquIl1RdvNXO"
    "L2EHvBzPczg84UcGPbx7jsjEb2Q40q6WvbsgDfQGjwv6FF2AkRdQfD7VejiF5Yb5VHFxHEh4KyGJd6mosdep9YuxXZAE/AEmSOc+"
    "37XgHekfB+B+gzU+KsuqYAqSglOKDl8bmZVGvIbScV9QZ2gN3mNV2bCH5v3Eov5U8lxZA63T2F1J7A3yDQo2KNK4Qy3KrYK8cRHp"
    "CGsvJhhiLTPAtYGjfr005uWB+5CaoQR0tC+EPS/HET1dqW9hzEjEBbiknKo5SW08EFeRGnZoMuPJyFBXxgl0TV6/vEaa7uHRbWKo"
    "MC4rSSa6HQycDp7CLsK0zTIiiIsci4xrqjgPaPXpsvOHQc2x2tKXClKg127nLMP6Rf+ul4ORpB/q996qrXH9dVFOzPN1ZIVLKGM6"
    "PXLa4aOkFx7SAQ9Voo6l1RQQmctu0quI+nU3axsavfOVsctcbN2l09e0IVp/LDO09eAR/MEoKyqcAKfiWvw67v0WDlIL2Pe4zVkh"
    "F7y8q0cBrUdicygG0199TTw9s7vbEwzR/iRZ30dGIKR/4eOvGAE="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQS1AgKEQgkGAI4AUIJbmFycmF0aW9uEgzbdv+O0QVYTLXtvWEaDKoP+PaA6GXCygehGSIwAtu1/CxgBUCjV8XvLEdeiovSqek4"
    "lHa7up3ZV0I0JS7KOeD/qccaaa3s1ZF9+pDPKvAHTnycDZrgBnwrufx4ICKFwMcM+WmbKINHkWxiy3YXoROYom0CmLd5ejuZ0Zai"
    "5zHipmktXPl7Se8hZRDggnn87jTy6G3JItb45bLi2VI5QQmM3ltRREQuTI4HEhpGksstjeAGDn6PcdXR5ipUnyFF8K8wmbaL/mjv"
    "3VmYv2VObyuHVkFXKwKk5PowZU4vInQ5gJ+3xEGrRspECi9c3CtJofUwZsd1qAiATgBVNiNqZ2Cm6A0S7WZir37DxLXIgvTFhtLn"
    "sQPDVtlv3T7oUtQNOnKviYBhxwVlw2yS8kvDJSZqKY4rRxeDogG4OrCTIOzZsM3RJ7GZcYP2lWIizur8olaw/E1FtWJcwFVES2B1"
    "nEW7hEuVH5s91bGsCwCy8/dHYHftL7MMfJyGk3OoEPAle4fGhIQeN79mbn3Fg1E4jlBv8PGpq0ti7r32HTJoVPOdFpXu1FAOKy5a"
    "b4II+igaa+Sr9d0B0Uc4nzmxLl8MPIhqusfkIWMZk2OFusNjSK7NPpKhLvjRaqyxvZjF2UzQ/xL2kaMZVihvJI3VdymyfZHIQxGg"
    "gDY6K8e0oLG2PYHKxRakcpNH7rT987wj9q1rBaTjokO6/izmjMQW8TMZQiBKBRZd+klMjDRTYj+kLlxsRgJUiyZcRHTEtZoTBZYM"
    "vPZW9I9Ejj5PXFun1ZXiWTymvXV/Ekn4l0NON0uR3h/1pENwO3auI3isb5xlzubzdp3K2msUlG4l6LJJUsduvnttG2X9byUpJFBl"
    "7xuTmmqWsonMWKhmPsLycsqaGqlHoCmZx9GzwAYFHE9qzsTd9uRFCleZhE9wwMkxw4ox6RHIAEhQqdJdKQAe+X40ODWksxmO27zW"
    "gziiUP6nS9u5drShyw7LkArDE64zLvhepqW/LJDk7jG4gOpDb0fc8OA9RebGbjYelB6l/7Z8/7sVnNIEn3WJgtiRajaVUtKOn6Ye"
    "9JEbm8aNEVpqODOMpWGOEOhL2yMA8UbqtQ9nL21YDpNbl+77eWfek8MTjfgxXY8zJ4ecMe9/phzxj70ICnqUsfaayvsIvlU5diZm"
    "b2YVhMZVl1b7p7kfulA5y9ueVfj5GJDKkvvL0rtIUHx+XnOdiiAk2Qy6bVjRptvHBJxw1CLjt5JIRNu7pipC7skzFbPxKs3Y1Cz+"
    "kpRWBQk9cQWwT4NjkotUSxilx3T0XnPCxCnIZvI4MPJBrQ7mueoWnTtMmB/TPhDVHd0ZLYZ4VhWUBnC+eBTEoE9Q7SzY5B/576IM"
    "xPKnanfT6/sDhzkc3k/KcsbX4WU4XyxeHG3neoSQFoGEc5gKnwaL5San0+0B4i/0MML19UH0mwlT3wxSzRWZGAE="
)

CLAUDE_OPUS_5_6_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011CiJr7SnFrDm3gqjUAFBC1",
    "content": [
        {
            "type": "thinking",
            "thinking": "I need to check what the system prompt asks for before the file read: "
            "it wants me to say which file comes next, then make the call. The user "
            "asked for the validation file to be read first. I'll read only that "
            "one, and I'm also going to consider edge cases like zero, negative, and "
            "non-integer inputs.\n"
            "\n",
            "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
        },
        {
            "type": "thinking",
            "thinking": "I'm reading shop/validation.py to see how validate_quantity rejects "
            "zero, negatives and non-integers, then comparing that against the "
            "tests.\n"
            "\n",
            "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
        },
        {
            "type": "tool_use",
            "id": "toolu_01UaeJM6JJ5fk6bTSz6roJ91",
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
        "output_tokens": 311,
        "output_tokens_details": {"thinking_tokens": 62},
        "service_tier": "standard",
        "inference_geo": "global",
        "speed": "standard",
    },
}

CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure_ai/claude-opus-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "x-api-key": "synthetic-azure-ai-key",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-opus-5-6",
        "messages": MESSAGES_REQUEST["messages"],
        "system": [{"type": "text", "text": MESSAGES_REQUEST["system"]}],
        "tools": MESSAGES_REQUEST["tools"],
        "stream": False,
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **CLAUDE_OPUS_5_6_RESPONSE_FIELDS,
        "model": "claude-opus-5-6",
    },
    expected_litellm_response={
        **MESSAGES_RESPONSE,
        **CLAUDE_OPUS_5_6_RESPONSE_FIELDS,
        "model": "azure_ai/claude-opus-5-6",
    },
)
