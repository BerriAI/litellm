import json
from typing import Final
from unittest.mock import ANY

from integration.translation.case import TranslationTestCase
from integration.translation.responses.templates import RESPONSES_REQUEST, RESPONSES_RESPONSE
from integration.translation.templates.anthropic import ANTHROPIC_MESSAGES_REQUEST, ANTHROPIC_MESSAGES_RESPONSE

CLAUDE_HAIKU_4_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "azure_ai/claude-haiku-4-5",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-haiku-4-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
    },
    mock_provider_response={
        "model": "claude-haiku-4-5-20251001",
        "id": "msg_011Cg7vB393hLWW1Xxq6d6vm",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello."}],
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
        "id": ANY,
        "created_at": ANY,
        "error": None,
        "incomplete_details": None,
        "instructions": "You are a terse assistant.",
        "metadata": {},
        "model": "azure_ai/claude-haiku-4-5",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello.", "annotations": []}],
                "phase": None,
            }
        ],
        "parallel_tool_calls": False,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": 64,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": {},
        "truncation": None,
        "usage": {
            "input_tokens": 17,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 17,
                "video_tokens": None,
                "cache_write_tokens": 0,
            },
            "output_tokens": 5,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 5},
            "total_tokens": 22,
            "cost": 4.2000000000000004e-05,
            "speed": "standard",
        },
        "user": None,
        "store": None,
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_SONNET_4_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "azure_ai/claude-sonnet-4-6",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
    },
    mock_provider_response={
        "model": "claude-sonnet-4-6",
        "id": "msg_011Cg7vCAx8gxwjwBr2R1kxz",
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
        "id": ANY,
        "created_at": ANY,
        "error": None,
        "incomplete_details": None,
        "instructions": "You are a terse assistant.",
        "metadata": {},
        "model": "azure_ai/claude-sonnet-4-6",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
                "phase": None,
            }
        ],
        "parallel_tool_calls": False,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": 64,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": {},
        "truncation": None,
        "usage": {
            "input_tokens": 18,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 18,
                "video_tokens": None,
                "cache_write_tokens": 0,
            },
            "output_tokens": 5,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 5},
            "total_tokens": 23,
            "cost": 0.000129,
            "speed": "standard",
        },
        "user": None,
        "store": None,
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_SONNET_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "azure_ai/claude-sonnet-5",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
    },
    mock_provider_response={
        "model": "claude-sonnet-5",
        "id": "msg_011CfjaxuLcxiEd4m9YZqXaA",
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
        "id": ANY,
        "created_at": ANY,
        "error": None,
        "incomplete_details": None,
        "instructions": "You are a terse assistant.",
        "metadata": {},
        "model": "azure_ai/claude-sonnet-5",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello.", "annotations": []}],
                "phase": None,
            }
        ],
        "parallel_tool_calls": False,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": 64,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": {},
        "truncation": None,
        "usage": {
            "input_tokens": 21,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 21,
                "video_tokens": None,
                "cache_write_tokens": 0,
            },
            "output_tokens": 6,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 6},
            "total_tokens": 27,
            "cost": 0.00010200000000000001,
        },
        "user": None,
        "store": None,
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_OPUS_4_8_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "azure_ai/claude-opus-4-8",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-opus-4-8",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
    },
    mock_provider_response={
        "model": "claude-opus-4-8",
        "id": "msg_011Cg7vBUGeH2HFZFTDxVdBh",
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
        "id": ANY,
        "created_at": ANY,
        "error": None,
        "incomplete_details": None,
        "instructions": "You are a terse assistant.",
        "metadata": {},
        "model": "azure_ai/claude-opus-4-8",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello.", "annotations": []}],
                "phase": None,
            }
        ],
        "parallel_tool_calls": False,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": 64,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": {},
        "truncation": None,
        "usage": {
            "input_tokens": 21,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 21,
                "video_tokens": None,
                "cache_write_tokens": 0,
            },
            "output_tokens": 6,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 6},
            "total_tokens": 27,
            "cost": 0.000255,
            "speed": "standard",
        },
        "user": None,
        "store": None,
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_SONNET_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "azure_ai/claude-sonnet-5-5",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
    },
    mock_provider_response={
        "model": "claude-sonnet-5-5",
        "id": "msg_011CfjayBjr8GfdBPi3hbif2",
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
        "id": ANY,
        "created_at": ANY,
        "error": None,
        "incomplete_details": None,
        "instructions": "You are a terse assistant.",
        "metadata": {},
        "model": "azure_ai/claude-sonnet-5-5",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello.", "annotations": []}],
                "phase": None,
            }
        ],
        "parallel_tool_calls": False,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": 64,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": {},
        "truncation": None,
        "usage": {
            "input_tokens": 23,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 23,
                "video_tokens": None,
                "cache_write_tokens": 0,
            },
            "output_tokens": 6,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 6},
            "total_tokens": 29,
            "cost": 0.000106,
        },
        "user": None,
        "store": None,
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_OPUS_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "azure_ai/claude-opus-5-5",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        "model": "claude-opus-5-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
    },
    mock_provider_response={
        "model": "claude-opus-5-5",
        "id": "msg_011CfjayXnc5jLujSNNoJpS2",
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
        "id": ANY,
        "created_at": ANY,
        "error": None,
        "incomplete_details": None,
        "instructions": "You are a terse assistant.",
        "metadata": {},
        "model": "azure_ai/claude-opus-5-5",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello.", "annotations": []}],
                "phase": None,
            }
        ],
        "parallel_tool_calls": False,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": 64,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": {},
        "truncation": None,
        "usage": {
            "input_tokens": 23,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 23,
                "video_tokens": None,
                "cache_write_tokens": 0,
            },
            "output_tokens": 6,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 6},
            "total_tokens": 29,
            "cost": 0.000212,
        },
        "user": None,
        "store": None,
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0: Final = (
    "CAQShAYKEAgSGAI4AUIIdGhpbmtpbmcSDEZBSweh3n+zsTFBbxoMzZxq5YKILAjNCjcbIjA/E3kpf/AnHsoj/+k5/+kv+0Zyyl0oHryOrbao"
    "+0ht+2v/fbBUPGLQ38xdnNmiFE4qoQXePJCj6Q5is8kKxhEYNop4kKbvzRimV2ER8yql54QSaKONKuCgt0W52r1s0b+7iLw+P2Le5sju8XVy"
    "9/c9h06rqUQu2ALeRsVDdTecLqPBWdfLtuePuMrRmLBDNERphdLekxUr9ABAFts/hhybR/HLiDSMkj08Axp+45skaChj7TPaGAQVg/dw7cWi"
    "QSA4atcKZk+CfkUu955LX6qaDRoNUOAC4i15y4VbfForUdVk7LBgvI4ynDZ0L4lAtwSIcfNj7sCBY6zyPAD/POQkuTo2jm2UtbMVx4bC6+Ci"
    "B6hAtvmA/MY6iIVUTGtordaFtKFcc8hTgr4uya2jeOp1pGN9dmABK2U4wIbyeCiYhJYskqQiVH3Va82hIHkg9oJvc4/4TMLT6nhmuaBsR9Eo"
    "8VgFlwmkw9gXF+8FMD/rPdwLjr7aHvyNDe2gW9YxEaiHk5g0ldtyRPj5hLZpMX4CJ1Uqjf2k5LJ5kXljJihoT5/Je516iVPoA0V7alAr1dOY"
    "Dxfajmd2o16yOrmJox/BwUGGqh4kPTgaavIKMWNwjaSeGTmd+pccQt4aKEzIk+X/Cst1UOS0vVVGdu/Z0q7MyrRMbfkne8B0i1lPRVhNtNwb"
    "32fig40YgYmLIagkHA+jXhBxvLUaB5Xj/TtEMXe6ZVdq7A3fJ72baBTcDQ5uXW4yd0G12QrFEaA2TGt8PNZsA2/G1ZW/iU6oZZIKx5o7Sgeg"
    "KNQk/tdXeS3cru7/bIlO6jMaGhYjDn3g42XKj16i6ri5WUVrrFeXq8Oq2Oh3IGIw+tL9RVf/lI/vp487EJcnMPiwWYeuIRwyyN8x/XiudCeE"
    "S8mAFwadQyCUHYyeOr/a2tRXwx0o0/lpXb4htqEZHdkOJmXtlR4Whda4NrzO7utcGAE="
)

CLAUDE_HAIKU_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "azure_ai/claude-haiku-5-5"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-haiku-5-5",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before "
                "suggesting a fix. Explain which file you need next, then call a read-only tool. "
                "Never change files. Use the responses client for this project review. Consider zero, "
                "negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-haiku-5-5",
        "id": "msg_011Cg37NSjwYJSDCvonTBaww",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to look at shop/validation.py to understand its contents, so I'll read "
                "through the first chunk of the file.\n\n",
                "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py`, starting with the `validate_quantity` function found "
                "in the search.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01NiAAsMCJRXggv46Zro96cN",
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
            "output_tokens": 205,
            "output_tokens_details": {"thinking_tokens": 73},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        "model": "azure_ai/claude-haiku-5-5",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I need to look at shop/validation.py to understand its contents, so I'll read "
                        "through the first chunk of the file.\n\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": json.dumps(
                    [
                        {
                            "type": "thinking",
                            "thinking": "I need to look at shop/validation.py to understand its contents, so I'll read "
                            "through the first chunk of the file.\n\n",
                            "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                        }
                    ],
                    separators=(",", ":"),
                ),
            },
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll read `shop/validation.py`, starting with the `validate_quantity` function found "
                        "in the search.",
                        "annotations": [],
                    }
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01NiAAsMCJRXggv46Zro96cN",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01NiAAsMCJRXggv46Zro96cN",
                "namespace": None,
                "status": "completed",
            },
        ],
        "usage": {
            "input_tokens": 877,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 4,
                "video_tokens": None,
                "cache_write_tokens": 873,
            },
            "output_tokens": 205,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 73, "text_tokens": 132},
            "total_tokens": 1082,
            "cost": 0.000212025,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I need to look at shop/validation.py to understand its contents, so I'll read "
                    "through the first chunk of the file.\n\n",
                    "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                }
            ],
        },
    },
)

CLAUDE_FABLE_5_1_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "azure_ai/claude-fable-5-1"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-fable-5-1",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before "
                "suggesting a fix. Explain which file you need next, then call a read-only tool. "
                "Never change files. Use the responses client for this project review. Consider zero, "
                "negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-1",
        "id": "msg_011Cg37P2hrNhVAyq9ahS7H9",
        "content": [
            {
                "type": "text",
                "text": "I'll read the validation function; reading the test file at the same time is "
                "independent of it, so I'll fetch both now.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01XZZ8P93YHKzXM5XGRZN7hs",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_use",
                "id": "toolu_01MpgANqoXoBcnhnsz81Q4Q7",
                "name": "read_file",
                "input": {"path": "tests/test_validation.py", "start_line": 1, "end_line": 30},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 232,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        "model": "azure_ai/claude-fable-5-1",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll read the validation function; reading the test file at the same time is "
                        "independent of it, so I'll fetch both now.",
                        "annotations": [],
                    }
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 40}',
                "call_id": "toolu_01XZZ8P93YHKzXM5XGRZN7hs",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01XZZ8P93YHKzXM5XGRZN7hs",
                "namespace": None,
                "status": "completed",
            },
            {
                "arguments": '{"path": "tests/test_validation.py", "start_line": 1, "end_line": 30}',
                "call_id": "toolu_01MpgANqoXoBcnhnsz81Q4Q7",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01MpgANqoXoBcnhnsz81Q4Q7",
                "namespace": None,
                "status": "completed",
            },
        ],
        "usage": {
            "input_tokens": 877,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 4,
                "video_tokens": None,
                "cache_write_tokens": 873,
            },
            "output_tokens": 232,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 232},
            "total_tokens": 1109,
            "cost": 0.022552500000000003,
            "speed": "standard",
        },
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS+AcKEAgkGAI4AUIIdGhpbmtpbmcSDB7AT31S4Ij+eFZkohoMFuaGolMJJUOK183SIjDN/PuLMqEwYt4dMWk7V0tVv2dcpLOJ"
    "LrB5fcFNXOhDyJNW8WxncouJQ1GdKs/eRfoqlQeAuQ7uGBIwrPG/TNDUw3ssgIO6DqPezxqQQVLfTDd3Jwt99fuTokHlOSNQRDm2"
    "VpRirP4pkz4SAN93DiqbH846d4SXgTqzKO8U71Hw+hqivc5q4NbNRiJJp0n6pDjng7jxUhFADqwPKLOl8ZkRC2nS/lpqEzFVROPh"
    "KqKXefCnL/C93zW+yCl3QRTkEFTn25IA5PZykxTto35sNNCz4L7rqJuYr4yGt5muuUK2995RwcQT4f228W1MjdXMYbI5Yx3uwm7Q"
    "gDZCB3gGayV+dP4TChRT5mahp3oXiTdWwDZGjEEiX98mXplBSEClIWWopH2u9hjCHPGI809I3pzZf7P8OiEpCTCewuCv+p+C7lyu"
    "RNfxAA7k9d8FALP6d0Rq1lmm8i2ZhER2JOc5gv2JmumWVhDKlEtreutwCRGtuMw2x8G9DnqrHeTv9EleHTbmYM9n6QbMaQ0A2ap+"
    "Y5PmBLaH6wOZneWwa5l6nROHZBo5ucsI4fe20qbk3vrGHHM8Njs1DBuNyYCdccV2yPKSCEtzvy+COVgNYThJbFHMX5UhxxeWKLlh"
    "L0mDKN30IGeK9Qn0ObQxF+W9z6+i7LCrEcZCTHoY5AmiFhOC2PI+W7MfAas2bIFZGbzkzg4+ZVKsSu6HskNlqKaUoL3pOtxVRzKz"
    "E3DfWS2y64QCW9PFLKyoN3R/UUKnQtkzWS/y8UpKKnozQX4fu5ZRls95geR4ajqJx7ruZNeCV5jZDavdaXmCN/Tfz90hBtOQ+sjW"
    "2eiTAQr5wh7GruBCfaXhAHJ7fQOdN1F0lpJKKqEtaGrULXWXpXhGAmgAvTVPeIA9H8vh+aaoJu9GPOIlT7RSKXjTAODyYL8QrPmB"
    "2SxkXV53VjtO7ozVyvSxwemiHTLqNQYMSFi3SDNSxZygo4eieXSS5DdY5oqPRqPbzG1IutSl4Kbv3bKpPkzJT4jWscBPv2IkBC5S"
    "AFqUik4+ZOGcXm2fq/Gm9waVFIFRTmkLEv0JVobnXygYSyyEgB3MO+3giI7/c52hvaC4vndM/n3qtYJIyvkylHBjwrp+0vvot7j6"
    "G7ysTYzLcBvziECufFj4JkhRUFI3w1RADH/PeqrjBrNvN9+8f79RfQf78mOfBRuVjan4+XpF+A2y9CZ7vtfyHwEOLaJXPCOAIjE4"
    "EdPnZ5ZslXuZAe2mxQ2d+5haL+9xkgjOhh02d+HRqyhTJ7wl38DiJKUN9XpuzBgB"
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQSsAcKEQgkGAI4AUIJbmFycmF0aW9uEgwUG0SuG11S4+p2pjYaDP3fFpNDyMecywTBoCIwT6GK9vHK8kejiJ4/8WNo3dpkG1LA"
    "lk+EdGhZbYYHXc/NzGm86y+M3X64w/U2tmAqKswGN8+4ZhuZ5rfISHm+SrliFRXl9Vesxa2ALQ3tD2FepAxKGTI1Ug5+JO7BZ/a3"
    "3rKYT6SRYGzxFAeJpYjsCFsYtRMCGMMnxSwV6qTvnAo+a7kxRsa9vtplBvMQC5vXQ5zciY1rt3Ttabit+1GcQQxmSiug119nEVJs"
    "VbThP4nirska4qBqvkJa7EbOlW5YiX5gNF5o8JxR9zjxAGp9ElF6EqADiqpnfSItE7b5uUM1kSeMaXsNhd3bbUh4qBgB5zg/LN/w"
    "lI2GlFNyRnjcUF7r8XOYbWGs9UbPMo6NKqsx+dXYQ/Qa+T4NFik5Gbx4xPE0z5GlbxcrWnixQP9BTmwsEaJe2ZncJ1BFdjoM4/9d"
    "EDfLYofTj/W/KSJBmmv1C5OLmhh+lNvciIG4L3GgYjdnve9UJUUsH+DqVBgSwHexPxugX1/6r2+CCSVbraZJ/xqpkv0Q/adaDTTk"
    "6P1Si8UCUhAWZZPZr0H8SC/TURvN+inYzDDaYgawVq4ajP4dlu3lTTvyIlNgji7CWC/2h5YLt/tLl6Kf0Jns9ov8btvbEryJ4Gbh"
    "Mm8lMjqohA+o2i0X/1WGgiflKgRJcvKv4pKrE4FlSCZ5bOIzi/g6jDOsvs1I10T+U8ORNcSuHJhGBSoUjzVaj489fo1XU2p+6Jw2"
    "bEJOw8NezyjD2RGzZDE4TX0R3sIF6YwKTPWJdbmtn9LQuff23M1lL5VX8kDe3Dhazn3cLyvYmWIBw5MuNf2nZ7+1d+Snx6s/h4/c"
    "BMoxSLhEg+vRExh9nE5vS/5kGeCxAM7zPnNfhTuuCcEUzVmk5b2bbjjaMP+YF5b0MQCz7QqeI3ZDICyTMTXbIBVsNlU/Y8E3Mk0i"
    "BDbqXajA/AeVfsyjkUxaCalYKFM4qZ60cGJweo6gEpw2wQ9gpihX/oUMuiLgFhS5gftDk+5twvrmHsFeDPsXkGKq0NoiGnSDdzQI"
    "2Sv9Nhhn+k+D10vRVTFi2fkrPSDDFLtAne08iC2PdoMQIVp813cSc5pdgYrOF0zfvzpKdEo3uU1QBejb8nGpUrEAP2zZBtOe+kLx"
    "NOjtFKv9hYshAwod+CHjdSOhtqYrhMmee9vrRaXGrPMYqvTlCLf0L3o9nP7QUHdk7hgB"
)

CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "azure_ai/claude-sonnet-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-sonnet-5-6",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting "
                "a fix. Explain which file you need next, then call a read-only tool. Never change "
                "files. Use the responses client for this project review. Consider zero, negative and "
                "non-integer quantities before choosing the next file to inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **{
            "model": "claude-sonnet-5-6",
            "id": "msg_011CiJr69RCpTWrArM1zpngQ",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'm going to read shop/validation.py first, since that's what the user "
                    "asked for, and I'm checking how it handles zero, negative, and "
                    "non-integer inputs before I decide anything. The test file could be "
                    "read alongside it, but I'll keep to the validation file for now, and "
                    "I'll say briefly which file I need next before making the call.\n"
                    "\n",
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'm next checking `validate_quantity` in `shop/validation.py` (line 18) "
                    "for how it handles zero, negatives, non-integers and other odd inputs, "
                    "so a fix doesn't break other cases.\n"
                    "\n",
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1,
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01UVWujME9b5Y8Lfi4NwN5pY",
                    "name": "read_file",
                    "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                    "caller": {"type": "direct"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 4,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 872,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 300,
                "output_tokens_details": {"thinking_tokens": 120},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        **{
            "model": "azure_ai/claude-sonnet-5-6",
            "output": [
                {
                    "type": "reasoning",
                    "id": ANY,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I'm going to read shop/validation.py first, since that's what "
                            "the user asked for, and I'm checking how it handles zero, "
                            "negative, and non-integer inputs before I decide anything. The "
                            "test file could be read alongside it, but I'll keep to the "
                            "validation file for now, and I'll say briefly which file I need "
                            "next before making the call.\n"
                            "\n"
                            "I'm next checking `validate_quantity` in `shop/validation.py` "
                            "(line 18) for how it handles zero, negatives, non-integers and "
                            "other odd inputs, so a fix doesn't break other cases.\n"
                            "\n",
                            "annotations": [],
                        }
                    ],
                    "phase": None,
                    "encrypted_content": '[{"type":"thinking","thinking":"I\'m going to read '
                    "shop/validation.py first, since that's what the user asked for, "
                    "and I'm checking how it handles zero, negative, and non-integer "
                    "inputs before I decide anything. The test file could be read "
                    "alongside it, but I'll keep to the validation file for now, and "
                    "I'll say briefly which file I need next before making the "
                    'call.\\n\\n","signature":"CAQS+AcKEAgkGAI4AUIIdGhpbmtpbmcSDB7AT31S4Ij+eFZkohoMFuaGolMJJUOK183SIjDN/PuLMqEwYt4dMWk7V0tVv2dcpLOJLrB5fcFNXOhDyJNW8WxncouJQ1GdKs/eRfoqlQeAuQ7uGBIwrPG/TNDUw3ssgIO6DqPezxqQQVLfTDd3Jwt99fuTokHlOSNQRDm2VpRirP4pkz4SAN93DiqbH846d4SXgTqzKO8U71Hw+hqivc5q4NbNRiJJp0n6pDjng7jxUhFADqwPKLOl8ZkRC2nS/lpqEzFVROPhKqKXefCnL/C93zW+yCl3QRTkEFTn25IA5PZykxTto35sNNCz4L7rqJuYr4yGt5muuUK2995RwcQT4f228W1MjdXMYbI5Yx3uwm7QgDZCB3gGayV+dP4TChRT5mahp3oXiTdWwDZGjEEiX98mXplBSEClIWWopH2u9hjCHPGI809I3pzZf7P8OiEpCTCewuCv+p+C7lyuRNfxAA7k9d8FALP6d0Rq1lmm8i2ZhER2JOc5gv2JmumWVhDKlEtreutwCRGtuMw2x8G9DnqrHeTv9EleHTbmYM9n6QbMaQ0A2ap+Y5PmBLaH6wOZneWwa5l6nROHZBo5ucsI4fe20qbk3vrGHHM8Njs1DBuNyYCdccV2yPKSCEtzvy+COVgNYThJbFHMX5UhxxeWKLlhL0mDKN30IGeK9Qn0ObQxF+W9z6+i7LCrEcZCTHoY5AmiFhOC2PI+W7MfAas2bIFZGbzkzg4+ZVKsSu6HskNlqKaUoL3pOtxVRzKzE3DfWS2y64QCW9PFLKyoN3R/UUKnQtkzWS/y8UpKKnozQX4fu5ZRls95geR4ajqJx7ruZNeCV5jZDavdaXmCN/Tfz90hBtOQ+sjW2eiTAQr5wh7GruBCfaXhAHJ7fQOdN1F0lpJKKqEtaGrULXWXpXhGAmgAvTVPeIA9H8vh+aaoJu9GPOIlT7RSKXjTAODyYL8QrPmB2SxkXV53VjtO7ozVyvSxwemiHTLqNQYMSFi3SDNSxZygo4eieXSS5DdY5oqPRqPbzG1IutSl4Kbv3bKpPkzJT4jWscBPv2IkBC5SAFqUik4+ZOGcXm2fq/Gm9waVFIFRTmkLEv0JVobnXygYSyyEgB3MO+3giI7/c52hvaC4vndM/n3qtYJIyvkylHBjwrp+0vvot7j6G7ysTYzLcBvziECufFj4JkhRUFI3w1RADH/PeqrjBrNvN9+8f79RfQf78mOfBRuVjan4+XpF+A2y9CZ7vtfyHwEOLaJXPCOAIjE4EdPnZ5ZslXuZAe2mxQ2d+5haL+9xkgjOhh02d+HRqyhTJ7wl38DiJKUN9XpuzBgB"},{"type":"thinking","thinking":"I\'m '
                    "next checking `validate_quantity` in `shop/validation.py` (line "
                    "18) for how it handles zero, negatives, non-integers and other "
                    "odd inputs, so a fix doesn't break other "
                    'cases.\\n\\n","signature":"CAQSsAcKEQgkGAI4AUIJbmFycmF0aW9uEgwUG0SuG11S4+p2pjYaDP3fFpNDyMecywTBoCIwT6GK9vHK8kejiJ4/8WNo3dpkG1LAlk+EdGhZbYYHXc/NzGm86y+M3X64w/U2tmAqKswGN8+4ZhuZ5rfISHm+SrliFRXl9Vesxa2ALQ3tD2FepAxKGTI1Ug5+JO7BZ/a33rKYT6SRYGzxFAeJpYjsCFsYtRMCGMMnxSwV6qTvnAo+a7kxRsa9vtplBvMQC5vXQ5zciY1rt3Ttabit+1GcQQxmSiug119nEVJsVbThP4nirska4qBqvkJa7EbOlW5YiX5gNF5o8JxR9zjxAGp9ElF6EqADiqpnfSItE7b5uUM1kSeMaXsNhd3bbUh4qBgB5zg/LN/wlI2GlFNyRnjcUF7r8XOYbWGs9UbPMo6NKqsx+dXYQ/Qa+T4NFik5Gbx4xPE0z5GlbxcrWnixQP9BTmwsEaJe2ZncJ1BFdjoM4/9dEDfLYofTj/W/KSJBmmv1C5OLmhh+lNvciIG4L3GgYjdnve9UJUUsH+DqVBgSwHexPxugX1/6r2+CCSVbraZJ/xqpkv0Q/adaDTTk6P1Si8UCUhAWZZPZr0H8SC/TURvN+inYzDDaYgawVq4ajP4dlu3lTTvyIlNgji7CWC/2h5YLt/tLl6Kf0Jns9ov8btvbEryJ4GbhMm8lMjqohA+o2i0X/1WGgiflKgRJcvKv4pKrE4FlSCZ5bOIzi/g6jDOsvs1I10T+U8ORNcSuHJhGBSoUjzVaj489fo1XU2p+6Jw2bEJOw8NezyjD2RGzZDE4TX0R3sIF6YwKTPWJdbmtn9LQuff23M1lL5VX8kDe3Dhazn3cLyvYmWIBw5MuNf2nZ7+1d+Snx6s/h4/cBMoxSLhEg+vRExh9nE5vS/5kGeCxAM7zPnNfhTuuCcEUzVmk5b2bbjjaMP+YF5b0MQCz7QqeI3ZDICyTMTXbIBVsNlU/Y8E3Mk0iBDbqXajA/AeVfsyjkUxaCalYKFM4qZ60cGJweo6gEpw2wQ9gpihX/oUMuiLgFhS5gftDk+5twvrmHsFeDPsXkGKq0NoiGnSDdzQI2Sv9Nhhn+k+D10vRVTFi2fkrPSDDFLtAne08iC2PdoMQIVp813cSc5pdgYrOF0zfvzpKdEo3uU1QBejb8nGpUrEAP2zZBtOe+kLxNOjtFKv9hYshAwod+CHjdSOhtqYrhMmee9vrRaXGrPMYqvTlCLf0L3o9nP7QUHdk7hgB"}]',
                },
                {
                    "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                    "call_id": "toolu_01UVWujME9b5Y8Lfi4NwN5pY",
                    "name": "read_file",
                    "type": "function_call",
                    "id": "fc_toolu_01UVWujME9b5Y8Lfi4NwN5pY",
                    "namespace": None,
                    "status": "completed",
                },
            ],
            "usage": {
                "input_tokens": 876,
                "input_tokens_details": {
                    "audio_tokens": None,
                    "cached_tokens": 872,
                    "cached_tokens_details": None,
                    "cache_write_tokens": 0,
                    "image_tokens": None,
                    "text_tokens": 4,
                    "video_tokens": None,
                },
                "output_tokens": 300,
                "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 120, "text_tokens": 180},
                "total_tokens": 1176,
                "cost": 0.0030952,
                "speed": "standard",
            },
            "provider_specific_fields": {
                "citations": None,
                "thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "I'm going to read "
                        "shop/validation.py first, since "
                        "that's what the user asked for, "
                        "and I'm checking how it handles "
                        "zero, negative, and non-integer "
                        "inputs before I decide anything. "
                        "The test file could be read "
                        "alongside it, but I'll keep to the "
                        "validation file for now, and I'll "
                        "say briefly which file I need next "
                        "before making the call.\n"
                        "\n",
                        "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                    },
                    {
                        "type": "thinking",
                        "thinking": "I'm next checking "
                        "`validate_quantity` in "
                        "`shop/validation.py` (line 18) for "
                        "how it handles zero, negatives, "
                        "non-integers and other odd inputs, "
                        "so a fix doesn't break other "
                        "cases.\n"
                        "\n",
                        "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1,
                    },
                ],
            },
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQSsAYKEAgkGAI4AUIIdGhpbmtpbmcSDB39mpfjPeG+ldYxYBoMpsKvew6BPmrmnbP4IjB0EzzSbsuNfO3sBNIO9VYOAqFgGHPi"
    "uhqwMnNTCNTn7DId9O60EAJCi1iXDKgz11QqzQW5c1/0UWLSKrPTKE0QTpSXz2kJCEWp828FbxO7cquwbg8Tq2jVKh8EoAHslQCT"
    "wLI7+db6vWvs/Cr3zZ9p2713jUGQVTP2wtQPvneXQcb2cdZN0B+1DLYe6f1FIoqfhLVwIhH8dgMYHNA5iG3Gses0ZfWhxw98mNYM"
    "PgyzA2Ss+6cF2d6t8OZe5c48CaUh3KOk/heonOCqFKsZDN8qH6QWGFHvu1JUe8VjG+aUfdqvearYWI/oU2lMbW71sl5V5d0lBF2Z"
    "6SUSoA0Uw4qUfq2fhS8kloK76DvgDR3f3+OqL9CYZ0FXHFxyH29ofITH3HuYjLYe8KblcPj25gxrljPe/HFzFP5+GVj+GqYQ+iOT"
    "3IfoROHGF0yBLU0shAJLWGHoeWfbAUw2r/qowzOec4xW3QOBedzf8E15acuLZP9oZIHwV7+Dylzk0Cz947gHKPneAItcmc3lRP3R"
    "ftQ4EkYJezY8wbydbooTxHWSIdGnbueyyC4SL7njT05JU7/vTkszDODsGb6SxXP9tOtj1xU3aSmF6xeaCKFstxrPc0Ji9oo+2YXg"
    "i0jwNQoYcHbmA9jVLEtI/62ZPKyHNwHukRdnUGaj8E7P0C4wmXK5j4MilLKBMGbvuzfv5dBRnuha+ylN6ZQ8mVccSazW4PrWZofX"
    "jiqGKyASyZj72m/ZUqf/ScCani3/6hpyLYRwkGIozsuLZCAGi0ObVtJsPwCTlfwMEfUcAwOSgzHHAlz9Uu9u1nyv0jlJQpmRDrOD"
    "0jdwCGRhc+WW6VKmaXFSn0eNVwGGJG7cZHNTmTn7oMci1QnD1nc6XKtF8Zo66gYLHb/i8ScMcPpbLS1TZqBtDnoiAl+b/JKcVBFA"
    "FCuTXJH79P9sshsrfl20t+CT13gYCgdtlcgGSBi5ST09TTd0w3McJzO2a2+1CEVt5Vo5tGOW2u2ziwr3rBdpRFqtUHvr2o0YAQ=="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQSpgcKEQgkGAI4AUIJbmFycmF0aW9uEgwsXK+PFxrdVxkF7YcaDJfS4JVmQc+hs24XxSIwRvA9PDcFVzUmqhmhFtFxewn79Bs5"
    "QRHsO8ckdtY4sE8m0EyGA4D+LU5QvwGeVPfvKsIGYPb0ZrI016o2n7Gx56lyaU+2brTRHyoXB6mWyaF8nJpKs9N7y+i3T6tJOYts"
    "0vCbIHLKhHE0384C3nv9XfqxULG1rHmzuvXsnDLuzrSdvmdoWkH4JrwOG6uidQB68dGFe5x4OFioFI/Uo6hkWUP7a6M4A28Y9lcb"
    "lsLYP4UwTpEcrpiZLwA/tb6pl5Y8/NVwArx6vBmNp8Uspgfiw2wTxP8hcvcuoi47mNJ9TuSO+P1yVi8PGEEYO49coZnIRxvf17qu"
    "KLPfbyMm8vBppQTg6WjZJoYCpuBFSjb6muWT8wSsFTywXJnSazqIt31OYqcV95rQ66AD/vyxcnk/+9Ea07snynvvDHqW+mhh6rgx"
    "0lthNRW5k8zCjkzSqJUWjwM3xBjh3GBnDdoWyFm+nVayffAj2aZCwlbFHF4Hh2/ZKKB0k1o0gWONNcUv2wm9hIDlM/kkb2czqAdv"
    "Z1DKKakhuejeoMg+1Vj4UGoaDlzTM2PiDamxxWoqzdXgocvbPjYat5Q7kjVy6lpMkV47a5Lwfo+qG+Wg9Wk6xJKKOBTBCGb9qGN2"
    "VMj20z9lMFSZtCnN/O1dppHyFg+KVDYIbrleZJMjTYJxp/dtbs8ytJcYfRHTNo6MPKZ1Vz5GTgPpRepTWGjbKXyyfSZVoBvfnikg"
    "4Z+Y41d5aTPriy2caOyjHBaKLY0sLr5VFYXIjGuWrhgUXuC40yeWurSQjeMRYoNeQAK2rbMgeb5n4EsWOnAUFELyU0qC67aCZYOQ"
    "WX3sEXDv4nYIqsA7M6/2Byr2aZV7CWW2qu5dJD6ztGv9T5N7kF6Jlr6qXMTKmDZX7DOGVpvKhoxxfdgDPmrcTfnmNXLmlPPyQloQ"
    "DCTmKLnJWfe1ne+jjdab5o0WpF73FPBZVfwJFzfL7japc6TeTW6B3vEoN9xNKVavVCTmxXlP5IA5mOHv3g+TRJ/S61h5tISJaqbW"
    "GsR62qpM6AZ30I2RIFjE3eSjjNLV25lJk9gNjmZ8oev/QK90/N7qT0ipFHVWFCrJxejZCl+wQb2t2oRSj02xPWl3UnQiPkFVlr/g"
    "3ZOeKs2fKJ6qoePuzFAJVkuz7FV6rn7rjuJDAzfrPFIR6ATJ6aX9GAE="
)

CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "azure_ai/claude-opus-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-opus-5-6",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting "
                "a fix. Explain which file you need next, then call a read-only tool. Never change "
                "files. Use the responses client for this project review. Consider zero, negative and "
                "non-integer quantities before choosing the next file to inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **{
            "model": "claude-opus-5-6",
            "id": "msg_011CiJr7jVqcwEDVKo5b4Y9R",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'll read the validation file first, since that's what the user asked "
                    "for, and leave the other files for later.\n"
                    "\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'm reading `shop/validation.py` from line 1 so I have the imports and "
                    "helpers, since `validate_quantity` begins at line 18.\n"
                    "\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01BYp4siqednpnCWj2fkxuqz",
                    "name": "read_file",
                    "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                    "caller": {"type": "direct"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 4,
                "cache_creation_input_tokens": 872,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 222,
                "output_tokens_details": {"thinking_tokens": 46},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        **{
            "model": "azure_ai/claude-opus-5-6",
            "output": [
                {
                    "type": "reasoning",
                    "id": ANY,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I'll read the validation file first, since that's what the user "
                            "asked for, and leave the other files for later.\n"
                            "\n"
                            "I'm reading `shop/validation.py` from line 1 so I have the "
                            "imports and helpers, since `validate_quantity` begins at line "
                            "18.\n"
                            "\n",
                            "annotations": [],
                        }
                    ],
                    "phase": None,
                    "encrypted_content": '[{"type":"thinking","thinking":"I\'ll read the validation file '
                    "first, since that's what the user asked for, and leave the "
                    "other files for "
                    'later.\\n\\n","signature":"CAQSsAYKEAgkGAI4AUIIdGhpbmtpbmcSDB39mpfjPeG+ldYxYBoMpsKvew6BPmrmnbP4IjB0EzzSbsuNfO3sBNIO9VYOAqFgGHPiuhqwMnNTCNTn7DId9O60EAJCi1iXDKgz11QqzQW5c1/0UWLSKrPTKE0QTpSXz2kJCEWp828FbxO7cquwbg8Tq2jVKh8EoAHslQCTwLI7+db6vWvs/Cr3zZ9p2713jUGQVTP2wtQPvneXQcb2cdZN0B+1DLYe6f1FIoqfhLVwIhH8dgMYHNA5iG3Gses0ZfWhxw98mNYMPgyzA2Ss+6cF2d6t8OZe5c48CaUh3KOk/heonOCqFKsZDN8qH6QWGFHvu1JUe8VjG+aUfdqvearYWI/oU2lMbW71sl5V5d0lBF2Z6SUSoA0Uw4qUfq2fhS8kloK76DvgDR3f3+OqL9CYZ0FXHFxyH29ofITH3HuYjLYe8KblcPj25gxrljPe/HFzFP5+GVj+GqYQ+iOT3IfoROHGF0yBLU0shAJLWGHoeWfbAUw2r/qowzOec4xW3QOBedzf8E15acuLZP9oZIHwV7+Dylzk0Cz947gHKPneAItcmc3lRP3RftQ4EkYJezY8wbydbooTxHWSIdGnbueyyC4SL7njT05JU7/vTkszDODsGb6SxXP9tOtj1xU3aSmF6xeaCKFstxrPc0Ji9oo+2YXgi0jwNQoYcHbmA9jVLEtI/62ZPKyHNwHukRdnUGaj8E7P0C4wmXK5j4MilLKBMGbvuzfv5dBRnuha+ylN6ZQ8mVccSazW4PrWZofXjiqGKyASyZj72m/ZUqf/ScCani3/6hpyLYRwkGIozsuLZCAGi0ObVtJsPwCTlfwMEfUcAwOSgzHHAlz9Uu9u1nyv0jlJQpmRDrOD0jdwCGRhc+WW6VKmaXFSn0eNVwGGJG7cZHNTmTn7oMci1QnD1nc6XKtF8Zo66gYLHb/i8ScMcPpbLS1TZqBtDnoiAl+b/JKcVBFAFCuTXJH79P9sshsrfl20t+CT13gYCgdtlcgGSBi5ST09TTd0w3McJzO2a2+1CEVt5Vo5tGOW2u2ziwr3rBdpRFqtUHvr2o0YAQ=="},{"type":"thinking","thinking":"I\'m '
                    "reading `shop/validation.py` from line 1 so I have the imports "
                    "and helpers, since `validate_quantity` begins at line "
                    '18.\\n\\n","signature":"CAQSpgcKEQgkGAI4AUIJbmFycmF0aW9uEgwsXK+PFxrdVxkF7YcaDJfS4JVmQc+hs24XxSIwRvA9PDcFVzUmqhmhFtFxewn79Bs5QRHsO8ckdtY4sE8m0EyGA4D+LU5QvwGeVPfvKsIGYPb0ZrI016o2n7Gx56lyaU+2brTRHyoXB6mWyaF8nJpKs9N7y+i3T6tJOYts0vCbIHLKhHE0384C3nv9XfqxULG1rHmzuvXsnDLuzrSdvmdoWkH4JrwOG6uidQB68dGFe5x4OFioFI/Uo6hkWUP7a6M4A28Y9lcblsLYP4UwTpEcrpiZLwA/tb6pl5Y8/NVwArx6vBmNp8Uspgfiw2wTxP8hcvcuoi47mNJ9TuSO+P1yVi8PGEEYO49coZnIRxvf17quKLPfbyMm8vBppQTg6WjZJoYCpuBFSjb6muWT8wSsFTywXJnSazqIt31OYqcV95rQ66AD/vyxcnk/+9Ea07snynvvDHqW+mhh6rgx0lthNRW5k8zCjkzSqJUWjwM3xBjh3GBnDdoWyFm+nVayffAj2aZCwlbFHF4Hh2/ZKKB0k1o0gWONNcUv2wm9hIDlM/kkb2czqAdvZ1DKKakhuejeoMg+1Vj4UGoaDlzTM2PiDamxxWoqzdXgocvbPjYat5Q7kjVy6lpMkV47a5Lwfo+qG+Wg9Wk6xJKKOBTBCGb9qGN2VMj20z9lMFSZtCnN/O1dppHyFg+KVDYIbrleZJMjTYJxp/dtbs8ytJcYfRHTNo6MPKZ1Vz5GTgPpRepTWGjbKXyyfSZVoBvfnikg4Z+Y41d5aTPriy2caOyjHBaKLY0sLr5VFYXIjGuWrhgUXuC40yeWurSQjeMRYoNeQAK2rbMgeb5n4EsWOnAUFELyU0qC67aCZYOQWX3sEXDv4nYIqsA7M6/2Byr2aZV7CWW2qu5dJD6ztGv9T5N7kF6Jlr6qXMTKmDZX7DOGVpvKhoxxfdgDPmrcTfnmNXLmlPPyQloQDCTmKLnJWfe1ne+jjdab5o0WpF73FPBZVfwJFzfL7japc6TeTW6B3vEoN9xNKVavVCTmxXlP5IA5mOHv3g+TRJ/S61h5tISJaqbWGsR62qpM6AZ30I2RIFjE3eSjjNLV25lJk9gNjmZ8oev/QK90/N7qT0ipFHVWFCrJxejZCl+wQb2t2oRSj02xPWl3UnQiPkFVlr/g3ZOeKs2fKJ6qoePuzFAJVkuz7FV6rn7rjuJDAzfrPFIR6ATJ6aX9GAE="}]',
                },
                {
                    "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                    "call_id": "toolu_01BYp4siqednpnCWj2fkxuqz",
                    "name": "read_file",
                    "type": "function_call",
                    "id": "fc_toolu_01BYp4siqednpnCWj2fkxuqz",
                    "namespace": None,
                    "status": "completed",
                },
            ],
            "usage": {
                "input_tokens": 876,
                "input_tokens_details": {
                    "audio_tokens": None,
                    "cached_tokens": 0,
                    "cached_tokens_details": None,
                    "cache_write_tokens": 872,
                    "image_tokens": None,
                    "text_tokens": 4,
                    "video_tokens": None,
                },
                "output_tokens": 222,
                "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 46, "text_tokens": 176},
                "total_tokens": 1098,
                "cost": 0.008816000000000001,
                "speed": "standard",
            },
            "provider_specific_fields": {
                "citations": None,
                "thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "I'll read the validation file "
                        "first, since that's what the user "
                        "asked for, and leave the other "
                        "files for later.\n"
                        "\n",
                        "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                    },
                    {
                        "type": "thinking",
                        "thinking": "I'm reading `shop/validation.py` "
                        "from line 1 so I have the imports "
                        "and helpers, since "
                        "`validate_quantity` begins at line "
                        "18.\n"
                        "\n",
                        "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                    },
                ],
            },
        },
    },
)
