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
    "CAQS4wcKEAgkGAI4AUIIdGhpbmtpbmcSDOyz37itizoYlK4H0RoMv1+1huGekZDKgLroIjBjv9UrWZ6Uxd4HPYNfMGuSXJnpQ3IK8mFEQEqk"
    "BuFZo+XoQJpaItjWPfFtYff+C1QqgAf3y5cZ88iFcPKYQ1spt27ol96ukB59C3X030aaVasyu6SBNwH/3CqOfXVFJre/fm1khgyRS+ISb1hV"
    "CxiGPAsN6vIWMuOAGfkrZUqmA1ZAZs7bggDExYl+r0rCP7Smmvfpl2sla1ZaLRVZ4oljixOzDrIx8GVnhavd27Qh5zZRybarcgxHPzEe4qWU"
    "DTioV500uvdY9RweGNQXkEf5mytw9atXbyD48SymWDFyw8hkSRFCHD6AnnWvmRt3FKC4nI4Xb4eJSwSMMEaHstj142hPlc4sJYz3A2Hr85aM"
    "urLh9QGNfaXJ21cb+xr1kbl+Y0bxznyWa3kNhjDYNcczxzgYj5mW5f6HfqgTJfr8MhQcHJZfbpIC7K0Uh0AgbE5ArA5Xwj70yPCN9uLUnVRm"
    "TUdlkXs+imMbvwfXTqbSY/I/C4Wow5yV1CQLG50xDK09wI38oarE9i50LwE/rUbH+rqlOzQXw32PUrNSQ9QQ+OLiULxziaVEzppEhfWB6aNa"
    "xRorl0osNRCFnlFuARol9iQualIJ20FNh6yBfSV+I7grPoABYEiDh1TqCJkK1If6mlo1RfkecbnGFXCTLCCIIeFJ9LYN9N8sZYPGOS54y4QH"
    "IWY3ogEZ0BUOfE9MznNssCgkaDmdOhDmO8jtPk6ls729a2prM7TeYKIhATqH6ecOs3oDZwZDmxjaKZKsQYvn/KhEZFdjhkuYCIYdzLpRq/5j"
    "CrA6GFQLuJr2oNt0dVeXt/60iHWhmBqOZjgxa/HJuR98TXMYq+DEvkscyzjrOCjZglDZRvHPLdRq+/2WoP8ujNGNlLxrTmaJSyqr/+zUunVF"
    "oFvDkhtdghG8FkhypBtRM5j5FHGW37Im1BpjXdkVv2r25Cw3E5oSgUt2kqx7+/kVWXN2DeAnGgG7Erh5f3VsGTT4oVfuO+RgtMwat/TAw5j+"
    "auEDYCloy6m0SthEmwEURlQFc8pvtPzuHQyF0PMBIxlX0csg70N+dWz++UZml2RotBBiUpyD0W4Z1U1Ptrbi47F0iUSF5SrNcGF/cmad0kLE"
    "bmeMuSVOqCWNUIy78ZvG1A2kx0daQDx7TAAJHhJxDoeslOapa/zknd6csaoUQ78uDApXcV79ylJzStm+jAZ4O0XmFLvb00yOXo3mJd4QvExQ"
    "nNdW6l5QM8cot/mLrVw9OcxnOUZGgKn9wwJjNRgB"
)


CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "azure_ai/claude-sonnet-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-sonnet-5-6",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the responses client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-6",
        "id": "msg_011CiSSth3FEdjXcpkFciorU",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll read shop/validation.py first, lines 1 to 60, since the user asked for that file and line 18 is where the function starts. I also want to check how zero, negative, and non-integer quantities are handled before picking the next file.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py`, where `validate_quantity` is defined. I'll check how it treats zero, negative and non-integer values (such as `1.5`, `\"2\"` or `True`) before choosing the next file.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01QnyxrPzGvYLmQPun1dsH8T",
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
            "output_tokens": 294,
            "output_tokens_details": {"thinking_tokens": 121},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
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
                        "text": "I'll read shop/validation.py first, lines 1 to 60, since the user asked for that file and line 18 is where the function starts. I also want to check how zero, negative, and non-integer quantities are handled before picking the next file.\n\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": '[{"type":"thinking","thinking":"I\'ll read shop/validation.py first, lines 1 to 60, since the user asked for that file and line 18 is where the function starts. I also want to check how zero, negative, and non-integer quantities are handled before picking the next file.\\n\\n","signature":"CAQS4wcKEAgkGAI4AUIIdGhpbmtpbmcSDOyz37itizoYlK4H0RoMv1+1huGekZDKgLroIjBjv9UrWZ6Uxd4HPYNfMGuSXJnpQ3IK8mFEQEqkBuFZo+XoQJpaItjWPfFtYff+C1QqgAf3y5cZ88iFcPKYQ1spt27ol96ukB59C3X030aaVasyu6SBNwH/3CqOfXVFJre/fm1khgyRS+ISb1hVCxiGPAsN6vIWMuOAGfkrZUqmA1ZAZs7bggDExYl+r0rCP7Smmvfpl2sla1ZaLRVZ4oljixOzDrIx8GVnhavd27Qh5zZRybarcgxHPzEe4qWUDTioV500uvdY9RweGNQXkEf5mytw9atXbyD48SymWDFyw8hkSRFCHD6AnnWvmRt3FKC4nI4Xb4eJSwSMMEaHstj142hPlc4sJYz3A2Hr85aMurLh9QGNfaXJ21cb+xr1kbl+Y0bxznyWa3kNhjDYNcczxzgYj5mW5f6HfqgTJfr8MhQcHJZfbpIC7K0Uh0AgbE5ArA5Xwj70yPCN9uLUnVRmTUdlkXs+imMbvwfXTqbSY/I/C4Wow5yV1CQLG50xDK09wI38oarE9i50LwE/rUbH+rqlOzQXw32PUrNSQ9QQ+OLiULxziaVEzppEhfWB6aNaxRorl0osNRCFnlFuARol9iQualIJ20FNh6yBfSV+I7grPoABYEiDh1TqCJkK1If6mlo1RfkecbnGFXCTLCCIIeFJ9LYN9N8sZYPGOS54y4QHIWY3ogEZ0BUOfE9MznNssCgkaDmdOhDmO8jtPk6ls729a2prM7TeYKIhATqH6ecOs3oDZwZDmxjaKZKsQYvn/KhEZFdjhkuYCIYdzLpRq/5jCrA6GFQLuJr2oNt0dVeXt/60iHWhmBqOZjgxa/HJuR98TXMYq+DEvkscyzjrOCjZglDZRvHPLdRq+/2WoP8ujNGNlLxrTmaJSyqr/+zUunVFoFvDkhtdghG8FkhypBtRM5j5FHGW37Im1BpjXdkVv2r25Cw3E5oSgUt2kqx7+/kVWXN2DeAnGgG7Erh5f3VsGTT4oVfuO+RgtMwat/TAw5j+auEDYCloy6m0SthEmwEURlQFc8pvtPzuHQyF0PMBIxlX0csg70N+dWz++UZml2RotBBiUpyD0W4Z1U1Ptrbi47F0iUSF5SrNcGF/cmad0kLEbmeMuSVOqCWNUIy78ZvG1A2kx0daQDx7TAAJHhJxDoeslOapa/zknd6csaoUQ78uDApXcV79ylJzStm+jAZ4O0XmFLvb00yOXo3mJd4QvExQnNdW6l5QM8cot/mLrVw9OcxnOUZGgKn9wwJjNRgB"}]',
            },
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll read `shop/validation.py`, where `validate_quantity` is defined. I'll check how it treats zero, negative and non-integer values (such as `1.5`, `\"2\"` or `True`) before choosing the next file.",
                        "annotations": [],
                    }
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01QnyxrPzGvYLmQPun1dsH8T",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01QnyxrPzGvYLmQPun1dsH8T",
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
            "output_tokens": 294,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 121, "text_tokens": 173},
            "total_tokens": 1170,
            "cost": 0.005128000000000001,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I'll read shop/validation.py first, lines 1 to 60, since the user asked for that file and line 18 is where the function starts. I also want to check how zero, negative, and non-integer quantities are handled before picking the next file.\n\n",
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                }
            ],
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS8AUKEAgkGAI4AUIIdGhpbmtpbmcSDH9acIkstXhELsm7lRoMqq5jOsqdBo/5QKsbIjDSMIV5tA3pnsbuWorK6+A2SCUCLTtN0QFuiiRK"
    "l4vRCripY0vE25UPgc+lo2LcazYqjQXTCRQ/Vu07k6AEm4UOvHHbC7dwIU+fj0I/Rl/lgV6iM3NNQfZ24lLnlrriZbDRM+GFvBG7lsZ0SGLF"
    "EEoi2cVAP1QbkQsnPv4S6ekyntc2oiJlXUkWCyq4kT5PKss/3eyiD/r9anz7qcUsnCwe3lProbwa0QSn/ezgUeDvd2YuJURitUxX0KhwGJVI"
    "nexsCzGVG2+b7f4jCOqeEkeTbWBR4q9czw8aNkGHKglyOP/vzPF7GemYVfBoo6FYKRpE+sU+ekjZTtEmJlNSlVXlywidzWOVnoJWry5uMbmi"
    "p+TmmVxurttHHa7YWaK4LlEoGuxQF4015TjyWYArnOcSirDQM2LJGyINr39dCibO3JTXZQujGqocCGmGJm+9kCyyBOSBzKczvNKzhjIC7JV1"
    "9XGZ5LsOxu6NtUqG4u5B0/yd6qPuLcP8WoOmy/euEmyHG/nMuCceDbdbZ2JQRuhRoGoMsclGfUEFX7+UF1zN9z9/RXZsgId9pbXYKYOIW66a"
    "A1IdJMOYSomIVAEKmjWvXP9ycwfcXtQ8eORXDFuxMs4En5bQhnjhsGzZCXSoJmBK4Sx09cqx/DAbUllfevywGotSoMfkK++H3aFMNu9pD+/4"
    "ibsMnTLgQrBP0jsCs7GqcHoyEhzO1CRqYhLzL/JNnJ0dbbB0IgZRq6Jm80/gSeyXfRpZECBony/8gzuhQlo93r3jlUMbk4yga4mQ1yhWnjkW"
    "G78Z1NMHH8p4YoK5x8Li+fxni97hzqcu+/K5mzLGoZxw3nAOLtfpKJenYZKHprRNAXSGs+lZR7TSSZNGbQvi1tjS1zAJUjZMUqF9/U7uOW72"
    "/QebrhJuR1KHyhz3HqzGLR11v3leXs6HmJsZhRgB"
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQSiwoKEQgkGAI4AUIJbmFycmF0aW9uEgw7NXJWfzbgxU8lRLEaDIfDgtSTMSX21eegjCIwayHqMZJxs0T3CKFFF/b3J4cIj2LoPGdnpJua"
    "LziR0OqgP2m2sDBPWU3ASvNV/nBXKqcJvLHW9u/Imfvm/v79lEVlBDqkHZ7RhDj9Q045QV+1D/mkHuAjHwN3/EQNuBrvpoxrSCHB1ywJed6X"
    "SpQ2Z1gnXcdpNmrfbibiETlTb+arB5yrmRGWQiWJ//Q8RYZs86dxWI/7hppZWWZhIrapphXJTr0OSLn0RJxHHvBo9CNIfFbfBXbg+pEazglD"
    "HfbWiaOwEfEDZS/a9iDatfxzULFvzIWxTAcUnviqWTrnrehyaibT3g5XJm+aSDEe2vpYnkI/w5qjJmnYF/pbGE+TaGzls6mTr9L8gziD7iqU"
    "+j0IVcg/cRo/T4BeMLBZvUpAm3A/SDCyMMFTJyeMPXEqexCIXT/eSM0E6xUmpzHc1KHGN7+oK3ZqNpgsRKghAnjAijMmMPsdBgWJ3/UQOq+i"
    "sAzb2rafO5NwYb0Rbg76iliK6KZxqJSmnzdECyMBpAXTwilk7Jc7/8mzG+3f5M+bco/XBFrsWTmDs+amGMFNILgAlK5vXRJN8jX69EM2l2y5"
    "9UY95abWuk/4YX2JlDypRdTwveTbUBVwFgsCad9EsIqOX4AwlPAgJnNjKP4vxuX4xEca1Hd943hl6xujePVF/sTH5/DeXpZ0DPjtf0O6jKqR"
    "bD08gB5CZ+DCgwRFtIZrrxeVMkZ5FfmMVZLexoFY2ZdRISZ0AhaJDYls0qJczVBgkraMcLXmRCczUulvub/BZks2gxjh2qUQMBF4KxsfWQGQ"
    "+U7lwmsok1u4yNAaeGN8yeCTt4fSPpXNaUgdkAOoVTFCwvbSxheIluCsunn6PwFaPOEQ7D1hKBJciD0YJued4Hqyh+NxfqMtn7Afm+ULlc+g"
    "6Pw37IjezfP1u986q8gpGQXpZ22lbzALBlm1UvEbB5cxKtFuOdVvvMcdlITtvUZP+hJDXndlMF/vxuSiJBgdFXOmnhfI5ekbBfzEIPaHZbIN"
    "Oel6/KI1TtduAWaNGvbyovfdkoA0nee0UjTQCCijziQBjcGw7cy5f39YEchMKXyY4ope17UUKWdiV8FjiSm7XOG6CBUlTC4UvKftq/Np6qIg"
    "V3TSDrQqlXQoxKHzOsEpK901+XWJUFgPM86ixA2P5q9oV2U8ZyzhqlQ8oesHf4NdALv9ycjrDI+ZrkA4+doSoS8NxIEEl8g/ItKls3G/MS20"
    "amLI3g5qqmNIF9pOQwhCQEG2qVvTE+2yTBKCwOOrWXmBU8yTbzqygBpd/Dyvb6n5VbeG22rX6hyi4acQOl+JasTOaPQAWBygiLJyZ9bZc3Gb"
    "0nU2WfvuUHg8M+KDSvPOi0/BDS6/8FQ+PgkC19Qk2KYzRFCmB/M0aJ6gUe33rse8u4xlyqC6SNf+Xr4fyA+pELg4JHMl1h9tQImuUF9Lh0CP"
    "l4Qd+/llhOxXQ/cnwG1BTyUWFVU4iKGJaJuyoriEGAQOk70yMKCuK9bs1qp/erbTcpNaYTcACT1wpaBH3qqHHaMdC4u6+Ly1DV8Wm3f2+V9Q"
    "ENXLed1KffU4/O6U+0OW75Pg9qfxvXOlLnKtgCRA1QfajyA5RcefTU/3+S8W+mRWih1DSsq2YEW+aabgFZ+cHCGKMltxwD3jgUgeji1jwnbY"
    "GAE="
)


CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "azure_ai/claude-opus-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-opus-5-6",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the responses client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-6",
        "id": "msg_011CiSStQMtos8Kse8zVTEP2",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll read the validation file first, then decide which file to look at next and call the tool. I also need to check how the code handles zero, negative, and non-integer inputs.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": 'I\'ll check `validate_quantity` in `shop/validation.py` for how it handles zero, negatives, and non-integers like `True` or `"2"`, starting from the top of the file.\n\n',
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01UhbXdEYgLGRY5pkPZPgxei",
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
            "output_tokens_details": {"thinking_tokens": 36},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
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
                        "text": "I'll read the validation file first, then decide which file to look at next and call the tool. I also need to check how the code handles zero, negative, and non-integer inputs.\n\nI'll check `validate_quantity` in `shop/validation.py` for how it handles zero, negatives, and non-integers like `True` or `\"2\"`, starting from the top of the file.\n\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": '[{"type":"thinking","thinking":"I\'ll read the validation file first, then decide which file to look at next and call the tool. I also need to check how the code handles zero, negative, and non-integer inputs.\\n\\n","signature":"CAQS8AUKEAgkGAI4AUIIdGhpbmtpbmcSDH9acIkstXhELsm7lRoMqq5jOsqdBo/5QKsbIjDSMIV5tA3pnsbuWorK6+A2SCUCLTtN0QFuiiRKl4vRCripY0vE25UPgc+lo2LcazYqjQXTCRQ/Vu07k6AEm4UOvHHbC7dwIU+fj0I/Rl/lgV6iM3NNQfZ24lLnlrriZbDRM+GFvBG7lsZ0SGLFEEoi2cVAP1QbkQsnPv4S6ekyntc2oiJlXUkWCyq4kT5PKss/3eyiD/r9anz7qcUsnCwe3lProbwa0QSn/ezgUeDvd2YuJURitUxX0KhwGJVInexsCzGVG2+b7f4jCOqeEkeTbWBR4q9czw8aNkGHKglyOP/vzPF7GemYVfBoo6FYKRpE+sU+ekjZTtEmJlNSlVXlywidzWOVnoJWry5uMbmip+TmmVxurttHHa7YWaK4LlEoGuxQF4015TjyWYArnOcSirDQM2LJGyINr39dCibO3JTXZQujGqocCGmGJm+9kCyyBOSBzKczvNKzhjIC7JV19XGZ5LsOxu6NtUqG4u5B0/yd6qPuLcP8WoOmy/euEmyHG/nMuCceDbdbZ2JQRuhRoGoMsclGfUEFX7+UF1zN9z9/RXZsgId9pbXYKYOIW66aA1IdJMOYSomIVAEKmjWvXP9ycwfcXtQ8eORXDFuxMs4En5bQhnjhsGzZCXSoJmBK4Sx09cqx/DAbUllfevywGotSoMfkK++H3aFMNu9pD+/4ibsMnTLgQrBP0jsCs7GqcHoyEhzO1CRqYhLzL/JNnJ0dbbB0IgZRq6Jm80/gSeyXfRpZECBony/8gzuhQlo93r3jlUMbk4yga4mQ1yhWnjkWG78Z1NMHH8p4YoK5x8Li+fxni97hzqcu+/K5mzLGoZxw3nAOLtfpKJenYZKHprRNAXSGs+lZR7TSSZNGbQvi1tjS1zAJUjZMUqF9/U7uOW72/QebrhJuR1KHyhz3HqzGLR11v3leXs6HmJsZhRgB"},{"type":"thinking","thinking":"I\'ll check `validate_quantity` in `shop/validation.py` for how it handles zero, negatives, and non-integers like `True` or `\\"2\\"`, starting from the top of the file.\\n\\n","signature":"CAQSiwoKEQgkGAI4AUIJbmFycmF0aW9uEgw7NXJWfzbgxU8lRLEaDIfDgtSTMSX21eegjCIwayHqMZJxs0T3CKFFF/b3J4cIj2LoPGdnpJuaLziR0OqgP2m2sDBPWU3ASvNV/nBXKqcJvLHW9u/Imfvm/v79lEVlBDqkHZ7RhDj9Q045QV+1D/mkHuAjHwN3/EQNuBrvpoxrSCHB1ywJed6XSpQ2Z1gnXcdpNmrfbibiETlTb+arB5yrmRGWQiWJ//Q8RYZs86dxWI/7hppZWWZhIrapphXJTr0OSLn0RJxHHvBo9CNIfFbfBXbg+pEazglDHfbWiaOwEfEDZS/a9iDatfxzULFvzIWxTAcUnviqWTrnrehyaibT3g5XJm+aSDEe2vpYnkI/w5qjJmnYF/pbGE+TaGzls6mTr9L8gziD7iqU+j0IVcg/cRo/T4BeMLBZvUpAm3A/SDCyMMFTJyeMPXEqexCIXT/eSM0E6xUmpzHc1KHGN7+oK3ZqNpgsRKghAnjAijMmMPsdBgWJ3/UQOq+isAzb2rafO5NwYb0Rbg76iliK6KZxqJSmnzdECyMBpAXTwilk7Jc7/8mzG+3f5M+bco/XBFrsWTmDs+amGMFNILgAlK5vXRJN8jX69EM2l2y59UY95abWuk/4YX2JlDypRdTwveTbUBVwFgsCad9EsIqOX4AwlPAgJnNjKP4vxuX4xEca1Hd943hl6xujePVF/sTH5/DeXpZ0DPjtf0O6jKqRbD08gB5CZ+DCgwRFtIZrrxeVMkZ5FfmMVZLexoFY2ZdRISZ0AhaJDYls0qJczVBgkraMcLXmRCczUulvub/BZks2gxjh2qUQMBF4KxsfWQGQ+U7lwmsok1u4yNAaeGN8yeCTt4fSPpXNaUgdkAOoVTFCwvbSxheIluCsunn6PwFaPOEQ7D1hKBJciD0YJued4Hqyh+NxfqMtn7Afm+ULlc+g6Pw37IjezfP1u986q8gpGQXpZ22lbzALBlm1UvEbB5cxKtFuOdVvvMcdlITtvUZP+hJDXndlMF/vxuSiJBgdFXOmnhfI5ekbBfzEIPaHZbINOel6/KI1TtduAWaNGvbyovfdkoA0nee0UjTQCCijziQBjcGw7cy5f39YEchMKXyY4ope17UUKWdiV8FjiSm7XOG6CBUlTC4UvKftq/Np6qIgV3TSDrQqlXQoxKHzOsEpK901+XWJUFgPM86ixA2P5q9oV2U8ZyzhqlQ8oesHf4NdALv9ycjrDI+ZrkA4+doSoS8NxIEEl8g/ItKls3G/MS20amLI3g5qqmNIF9pOQwhCQEG2qVvTE+2yTBKCwOOrWXmBU8yTbzqygBpd/Dyvb6n5VbeG22rX6hyi4acQOl+JasTOaPQAWBygiLJyZ9bZc3Gb0nU2WfvuUHg8M+KDSvPOi0/BDS6/8FQ+PgkC19Qk2KYzRFCmB/M0aJ6gUe33rse8u4xlyqC6SNf+Xr4fyA+pELg4JHMl1h9tQImuUF9Lh0CPl4Qd+/llhOxXQ/cnwG1BTyUWFVU4iKGJaJuyoriEGAQOk70yMKCuK9bs1qp/erbTcpNaYTcACT1wpaBH3qqHHaMdC4u6+Ly1DV8Wm3f2+V9QENXLed1KffU4/O6U+0OW75Pg9qfxvXOlLnKtgCRA1QfajyA5RcefTU/3+S8W+mRWih1DSsq2YEW+aabgFZ+cHCGKMltxwD3jgUgeji1jwnbYGAE="}]',
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01UhbXdEYgLGRY5pkPZPgxei",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01UhbXdEYgLGRY5pkPZPgxei",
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
            "output_tokens": 357,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 36, "text_tokens": 321},
            "total_tokens": 1233,
            "cost": 0.011516000000000002,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I'll read the validation file first, then decide which file to look at next and call the tool. I also need to check how the code handles zero, negative, and non-integer inputs.\n\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": 'I\'ll check `validate_quantity` in `shop/validation.py` for how it handles zero, negatives, and non-integers like `True` or `"2"`, starting from the top of the file.\n\n',
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                },
            ],
        },
    },
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0: Final = (
    "CAQSzwcKEAgkGAI4AUIIdGhpbmtpbmcSDL9LIXORWpZa6u6A0hoMRLJMmDgwJiG15Ja8IjAKGPEdzwTM44Ai9CB8Y7U+0w3+2ZoL4EkyJyGu"
    "qyXBBHF2aNR5sINANBQV34VZwuUq7AYh8R8o7ff3Yd/BpXY/BAhvd79hY/qoMfY/6RQmsFSdoQmXr0Vp6H+LRrePyT24xu0EGHYAciy16bwk"
    "0K19qByudByu7sYTNSac4I8mlZpi2qN0B7EvCqmlliI03dYyZB6EZgHcWtExedKictwAEHL4zYppz6Iekb4vCTIVg8MB9NXajJGH6eAcS1rM"
    "rgtazKsiF8ED5fJ34DCPFURhbawww+UYh4ssMup+mnanpCQ4Rwx0ckRdsaQ8gKkdYGHE2UUsukuFaZE/Uvxj9WK2VAPkYTcH0MsKNezysdU0"
    "1DUiVdQ7+pL/D9/F7rX3vSq5byatgMpzA5H4BEXplbBXSf4g4IQW4zMmfPKaSDlvMu54HI3ceJZEyyJpoqA5TLqt4hhBM6iX0Mnx6pynlpw+"
    "cJSuNauG4ViFXrwEHGLshJYmWMIQfl6TFON2magqUSFXnb7X8He6ucOkiC6RM2Q0SS3h7KnoJyGgambiS+tfdHsWY1pElWNsafQx4tFL4QuM"
    "+pbAEA/P5yEtEAQjI6cMVBzHyi4vH83UOf9wZXCaNmzy/Y75jeXXDl7myueqLZXEGPGNq4D2INOE9EBZgxeMkeAc3J6AjjzdK8cSuqDTeBvp"
    "vRRSJQs0Kmk0ycPk8lNrKM00k7ufhvRFaAadSwqP8R2CL+AXtVSlnrTakMjsu6fJJgZL3y9nDH2eekXN0SVdbj2xA4fg3IkWJlnib84vUqsE"
    "IP5yOJgnxsFrgP4cPoZXpbTIpp3C6MHkw+v35kR/OmPlZYCi/BUbrlhi+gh09FV5GBXdEPz2tBtdx0siQlJeHnBw4frYlm24y7MEKK/Bpo/H"
    "8bvtIOy1qYDI+y3OF4+iVYqLjGjd2uhVBXwKxOaqsmXex1XgRgtD1xw+AhXTEyz6M/5+5yled8PpPL0DjCY+Y9Y8H8Mh45EAyADpk6p9rdyN"
    "RFEmZcnd37Js6wW6iDGgb6Tu1jf6UAmYdxr1Q0rF1Fquib6IZ6XNK/PCJ+6U67pwnJ7Rd6YK9EN3U2Ndjr6KQOwJ24UGkmUt9yZwPiQvD+va"
    "IKqVCrSG42yo+AiOP7kw2nWh/h2+g11yjC/zT0ahpPv2X5xGu6dm51hOiXpxMnw7k+Hq8Sq8hem004hXPqi8LYrcJXXLnu29Wx5vc0/gHJ/E"
    "BC7GOIkg9GkYAQ=="
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1: Final = (
    "CAQSzAcKEQgkGAI4AUIJbmFycmF0aW9uEgxbE/tae2B01e9FfIUaDL1mSzFn10OVvVXZEyIwuVL2MSlHkKe8av+Pm7DZZSNmC3Z4jkWVZq7J"
    "AtrVedMSM94tnUPT+c7Ckjwp0OlmKugG2sqOHFox9PgYWf2xc4ux4Ta+W4DcSKNDVCg5XO60+a+Yq+G/7yuYF4lvQb3/JNIgKfsvUVttwERJ"
    "QF7XLfHNvhbWuHQ5ULHahitsYGREhSxcaSj95ZkJKZFQuulBKAG6nFqQIouXGlLA5uoHx8Y5iqUry0b3f0m7Kl9ROlwFlcSN1soZARScIMS5"
    "ts1uJAMlwA06AJ2V0x9DRGPK0EQC0RMINLeb/kBH6QhEbZynhS8IX2ark4awybvr9LvXgidmuNgcwlbWux4eQ1J3jDvyzzBKkaSbhiRSLEur"
    "7PTgb8VHYFAkHkfHC5qX4TkreGRdSIu2WB8209UqfPbZ3FBDYl/w4qUi9idsgrgoc9/W57c9dQxB8/Rg4EPbBmw7TZr8u/sXftV6b1epfGOu"
    "VgBAI2B+10BvE7fO/hohRrjcdqYcxWHA9cPjvky4jFFcLX0bxEzNiXXn393h9KTERHWGSf4zZUydPxakkuEkahiAvIgQLxiRlzVzineOhsom"
    "oGQ6Ndx05qFH3AUCabSHeAjRNabXAklMqKWwdqq1vRm3TsC5kKI63FXJGzaHn44KzR3wo1mTthyk2/wRepglePwvDbP2/dfTkzCvJveBlqJX"
    "NWo7oc4A/whYWDzOJWRwS3pxqRZFU+u17mhSe/vKg6XM0UIBj5hGXPQNp5hiKjE0IcSgKKdGJ5BgI2JOzwqrAGBbkIMnXKlJ5ekj4irQsqaW"
    "++uMfyV14aOo6PF32HuvnhN4mw39F9TNyMnXrqw4bdNoPmbg7L6oKUEZwnANWSk/qb3+nXd8ruPuu/fEBBirbTuwxpcospkPk/QWH7Sb1L/U"
    "lJvO0x3+V5BEmt2QmulsbYP3RlHnF2T4oKgOgUNBPi7sjM3MIlr1bFEn+w9XOSCKXFWKDI4SsVz+ludL8NnggHMUpB7BP5J2XMlVpoYY4Tcc"
    "G0cuYE3K9nFwqWgNOuQ6H+U1r79SwXD0ziSeiaivXp9AeGNTFvoTtxazIV77zDTxAarTvyFmxn4Z/2OOyQNBbGPrl0Cq9gdAtIdCydo0O2Jv"
    "nYs7wx8nEDwOknXDp/IMZI5aPbh3RMzTob7PZXU8bUqFfVN4kFFAx7ftrFjb4z3bGb0ujBBaQ6RNVQaXJBre54g0j7OrpjG5AKJ4pblo1fMt"
    "S5vTkj8YAQ=="
)


CLAUDE_FABLE_5_2_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "azure_ai/claude-fable-5-2"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-fable-5-2",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the responses client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-2",
        "id": "msg_011CiSSsTZbusgqnAiWi9YHY",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need the validation file before anything else, so I'll read it first and leave the tests file for later. The function sits around line 18, so I'll pull lines 1 through 60 to get the imports along with it.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading `validate_quantity` in `shop/validation.py` at line 18, starting from the top of the file to see its imports, constants and helpers.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01YH25jWgKEaNyAiCFEM1RHy",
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
            "output_tokens_details": {"thinking_tokens": 99},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        "model": "azure_ai/claude-fable-5-2",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I need the validation file before anything else, so I'll read it first and leave the tests file for later. The function sits around line 18, so I'll pull lines 1 through 60 to get the imports along with it.\n\nI'm reading `validate_quantity` in `shop/validation.py` at line 18, starting from the top of the file to see its imports, constants and helpers.\n\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": '[{"type":"thinking","thinking":"I need the validation file before anything else, so I\'ll read it first and leave the tests file for later. The function sits around line 18, so I\'ll pull lines 1 through 60 to get the imports along with it.\\n\\n","signature":"CAQSzwcKEAgkGAI4AUIIdGhpbmtpbmcSDL9LIXORWpZa6u6A0hoMRLJMmDgwJiG15Ja8IjAKGPEdzwTM44Ai9CB8Y7U+0w3+2ZoL4EkyJyGuqyXBBHF2aNR5sINANBQV34VZwuUq7AYh8R8o7ff3Yd/BpXY/BAhvd79hY/qoMfY/6RQmsFSdoQmXr0Vp6H+LRrePyT24xu0EGHYAciy16bwk0K19qByudByu7sYTNSac4I8mlZpi2qN0B7EvCqmlliI03dYyZB6EZgHcWtExedKictwAEHL4zYppz6Iekb4vCTIVg8MB9NXajJGH6eAcS1rMrgtazKsiF8ED5fJ34DCPFURhbawww+UYh4ssMup+mnanpCQ4Rwx0ckRdsaQ8gKkdYGHE2UUsukuFaZE/Uvxj9WK2VAPkYTcH0MsKNezysdU01DUiVdQ7+pL/D9/F7rX3vSq5byatgMpzA5H4BEXplbBXSf4g4IQW4zMmfPKaSDlvMu54HI3ceJZEyyJpoqA5TLqt4hhBM6iX0Mnx6pynlpw+cJSuNauG4ViFXrwEHGLshJYmWMIQfl6TFON2magqUSFXnb7X8He6ucOkiC6RM2Q0SS3h7KnoJyGgambiS+tfdHsWY1pElWNsafQx4tFL4QuM+pbAEA/P5yEtEAQjI6cMVBzHyi4vH83UOf9wZXCaNmzy/Y75jeXXDl7myueqLZXEGPGNq4D2INOE9EBZgxeMkeAc3J6AjjzdK8cSuqDTeBvpvRRSJQs0Kmk0ycPk8lNrKM00k7ufhvRFaAadSwqP8R2CL+AXtVSlnrTakMjsu6fJJgZL3y9nDH2eekXN0SVdbj2xA4fg3IkWJlnib84vUqsEIP5yOJgnxsFrgP4cPoZXpbTIpp3C6MHkw+v35kR/OmPlZYCi/BUbrlhi+gh09FV5GBXdEPz2tBtdx0siQlJeHnBw4frYlm24y7MEKK/Bpo/H8bvtIOy1qYDI+y3OF4+iVYqLjGjd2uhVBXwKxOaqsmXex1XgRgtD1xw+AhXTEyz6M/5+5yled8PpPL0DjCY+Y9Y8H8Mh45EAyADpk6p9rdyNRFEmZcnd37Js6wW6iDGgb6Tu1jf6UAmYdxr1Q0rF1Fquib6IZ6XNK/PCJ+6U67pwnJ7Rd6YK9EN3U2Ndjr6KQOwJ24UGkmUt9yZwPiQvD+vaIKqVCrSG42yo+AiOP7kw2nWh/h2+g11yjC/zT0ahpPv2X5xGu6dm51hOiXpxMnw7k+Hq8Sq8hem004hXPqi8LYrcJXXLnu29Wx5vc0/gHJ/EBC7GOIkg9GkYAQ=="},{"type":"thinking","thinking":"I\'m reading `validate_quantity` in `shop/validation.py` at line 18, starting from the top of the file to see its imports, constants and helpers.\\n\\n","signature":"CAQSzAcKEQgkGAI4AUIJbmFycmF0aW9uEgxbE/tae2B01e9FfIUaDL1mSzFn10OVvVXZEyIwuVL2MSlHkKe8av+Pm7DZZSNmC3Z4jkWVZq7JAtrVedMSM94tnUPT+c7Ckjwp0OlmKugG2sqOHFox9PgYWf2xc4ux4Ta+W4DcSKNDVCg5XO60+a+Yq+G/7yuYF4lvQb3/JNIgKfsvUVttwERJQF7XLfHNvhbWuHQ5ULHahitsYGREhSxcaSj95ZkJKZFQuulBKAG6nFqQIouXGlLA5uoHx8Y5iqUry0b3f0m7Kl9ROlwFlcSN1soZARScIMS5ts1uJAMlwA06AJ2V0x9DRGPK0EQC0RMINLeb/kBH6QhEbZynhS8IX2ark4awybvr9LvXgidmuNgcwlbWux4eQ1J3jDvyzzBKkaSbhiRSLEur7PTgb8VHYFAkHkfHC5qX4TkreGRdSIu2WB8209UqfPbZ3FBDYl/w4qUi9idsgrgoc9/W57c9dQxB8/Rg4EPbBmw7TZr8u/sXftV6b1epfGOuVgBAI2B+10BvE7fO/hohRrjcdqYcxWHA9cPjvky4jFFcLX0bxEzNiXXn393h9KTERHWGSf4zZUydPxakkuEkahiAvIgQLxiRlzVzineOhsomoGQ6Ndx05qFH3AUCabSHeAjRNabXAklMqKWwdqq1vRm3TsC5kKI63FXJGzaHn44KzR3wo1mTthyk2/wRepglePwvDbP2/dfTkzCvJveBlqJXNWo7oc4A/whYWDzOJWRwS3pxqRZFU+u17mhSe/vKg6XM0UIBj5hGXPQNp5hiKjE0IcSgKKdGJ5BgI2JOzwqrAGBbkIMnXKlJ5ekj4irQsqaW++uMfyV14aOo6PF32HuvnhN4mw39F9TNyMnXrqw4bdNoPmbg7L6oKUEZwnANWSk/qb3+nXd8ruPuu/fEBBirbTuwxpcospkPk/QWH7Sb1L/UlJvO0x3+V5BEmt2QmulsbYP3RlHnF2T4oKgOgUNBPi7sjM3MIlr1bFEn+w9XOSCKXFWKDI4SsVz+ludL8NnggHMUpB7BP5J2XMlVpoYY4TccG0cuYE3K9nFwqWgNOuQ6H+U1r79SwXD0ziSeiaivXp9AeGNTFvoTtxazIV77zDTxAarTvyFmxn4Z/2OOyQNBbGPrl0Cq9gdAtIdCydo0O2JvnYs7wx8nEDwOknXDp/IMZI5aPbh3RMzTob7PZXU8bUqFfVN4kFFAx7ftrFjb4z3bGb0ujBBaQ6RNVQaXJBre54g0j7OrpjG5AKJ4pblo1fMtS5vTkj8YAQ=="}]',
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01YH25jWgKEaNyAiCFEM1RHy",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01YH25jWgKEaNyAiCFEM1RHy",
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
                "cache_write_tokens": 873,
                "image_tokens": None,
                "text_tokens": 4,
                "video_tokens": None,
            },
            "output_tokens": 284,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 99, "text_tokens": 185},
            "total_tokens": 1161,
            "cost": 0.020122,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I need the validation file before anything else, so I'll read it first and leave the tests file for later. The function sits around line 18, so I'll pull lines 1 through 60 to get the imports along with it.\n\n",
                    "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'm reading `validate_quantity` in `shop/validation.py` at line 18, starting from the top of the file to see its imports, constants and helpers.\n\n",
                    "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
                },
            ],
        },
    },
)
