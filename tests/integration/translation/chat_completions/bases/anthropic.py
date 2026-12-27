from typing import Final
from unittest.mock import ANY

from integration._support.client import object_value
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.templates import (
    CHAT_COMPLETIONS_REQUEST,
    CHAT_COMPLETIONS_RESPONSE,
    CODING_AGENT_REQUEST,
    CODING_AGENT_RESPONSE,
)
from integration.translation.templates.anthropic import (
    ANTHROPIC_AGENT_REQUEST,
    ANTHROPIC_AGENT_RESPONSE,
    ANTHROPIC_MESSAGES_REQUEST,
    ANTHROPIC_MESSAGES_RESPONSE,
)

CLAUDE_HAIKU_4_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "anthropic/claude-haiku-4-5",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
        "id": "msg_011Cg7v1TRmiNAjM2RRxcxF8",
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
        "created": ANY,
        "model": "anthropic/claude-haiku-4-5",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": "Hello.",
                    "role": "assistant",
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            }
        ],
        "usage": {
            "completion_tokens": 5,
            "prompt_tokens": 17,
            "total_tokens": 22,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 5},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 17,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "not_available",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_SONNET_4_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "anthropic/claude-sonnet-4-6",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
        "id": "msg_011Cg7v28wK6VaszM4tL4D6n",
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
            "inference_geo": "global",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "id": ANY,
        "created": ANY,
        "model": "anthropic/claude-sonnet-4-6",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": "Hello!",
                    "role": "assistant",
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            }
        ],
        "usage": {
            "completion_tokens": 5,
            "prompt_tokens": 18,
            "total_tokens": 23,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 5},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 18,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)


CLAUDE_FABLE_5_TEST_CASE: Final = TranslationTestCase(
    scenario="agent_tools",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CODING_AGENT_REQUEST, "model": "anthropic/claude-fable-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "content-type": "application/json",
        "x-api-key": "synthetic-agent-key",
        "anthropic-version": "2023-06-01",
    },
    expected_provider_request={
        **ANTHROPIC_AGENT_REQUEST,
        "model": "claude-fable-5",
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "low"},
    },
    mock_provider_response={
        **ANTHROPIC_AGENT_RESPONSE,
        "model": "claude-fable-5",
        "id": "msg_011Cg3Kre4kW64wgdnJZesno",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_017kyzUjeWYmUvPe1JuA3sP9",
                "name": "search_code",
                "input": {"query": "retries_remaining"},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_use",
                "id": "toolu_01LJUyCenUD37DbG5waJEG3r",
                "name": "run_tests",
                "input": {"path": "tests/test_retry.py"},
                "caller": {"type": "direct"},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {
            **object_value(ANTHROPIC_AGENT_RESPONSE["usage"]),
            "input_tokens": 1184,
            "output_tokens": 105,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        **CODING_AGENT_RESPONSE,
        "model": "anthropic/claude-fable-5",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "caller": {"type": "direct"},
                            "function": {"arguments": '{"query": "retries_remaining"}', "name": "search_code"},
                            "id": "toolu_017kyzUjeWYmUvPe1JuA3sP9",
                            "type": "function",
                        },
                        {
                            "index": 1,
                            "caller": {"type": "direct"},
                            "function": {"arguments": '{"path": "tests/test_retry.py"}', "name": "run_tests"},
                            "id": "toolu_01LJUyCenUD37DbG5waJEG3r",
                            "type": "function",
                        },
                    ],
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                    "content": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 105,
            "prompt_tokens": 1184,
            "total_tokens": 1289,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 105},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 1184,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)


CLAUDE_OPUS_5_TEST_CASE: Final = TranslationTestCase(
    scenario="agent_tools",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CODING_AGENT_REQUEST, "model": "anthropic/claude-opus-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "content-type": "application/json",
        "x-api-key": "synthetic-agent-key",
        "anthropic-version": "2023-06-01",
    },
    expected_provider_request={
        **ANTHROPIC_AGENT_REQUEST,
        "model": "claude-opus-5",
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "low"},
    },
    mock_provider_response={
        **ANTHROPIC_AGENT_RESPONSE,
        "model": "claude-opus-5",
        "id": "msg_011Cg3Kpga2JLhw4zru2itKu",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_01NFinjr4AyFZJJ1g44QYJJJ",
                "name": "search_code",
                "input": {"query": "retries_remaining"},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_use",
                "id": "toolu_018ZYT8DgJn6QPmdWqASvZnS",
                "name": "run_tests",
                "input": {"path": "tests/test_retry.py"},
                "caller": {"type": "direct"},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {
            **object_value(ANTHROPIC_AGENT_RESPONSE["usage"]),
            "input_tokens": 1180,
            "output_tokens": 105,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        **CODING_AGENT_RESPONSE,
        "model": "anthropic/claude-opus-5",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "caller": {"type": "direct"},
                            "function": {"arguments": '{"query": "retries_remaining"}', "name": "search_code"},
                            "id": "toolu_01NFinjr4AyFZJJ1g44QYJJJ",
                            "type": "function",
                        },
                        {
                            "index": 1,
                            "caller": {"type": "direct"},
                            "function": {"arguments": '{"path": "tests/test_retry.py"}', "name": "run_tests"},
                            "id": "toolu_018ZYT8DgJn6QPmdWqASvZnS",
                            "type": "function",
                        },
                    ],
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                    "content": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 105,
            "prompt_tokens": 1180,
            "total_tokens": 1285,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 105},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 1180,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_SONNET_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "anthropic/claude-sonnet-5",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
        "id": "msg_011Cg7v2SdRUNPAvGScTF7au",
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
        "created": ANY,
        "model": "anthropic/claude-sonnet-5",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": "Hello.",
                    "role": "assistant",
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            }
        ],
        "usage": {
            "completion_tokens": 6,
            "prompt_tokens": 21,
            "total_tokens": 27,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 6},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 21,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_OPUS_4_8_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "anthropic/claude-opus-4-8",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
        "id": "msg_011Cg7v1hPQMJ1QhaC8HaSfQ",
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
        "created": ANY,
        "model": "anthropic/claude-opus-4-8",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": "Hello.",
                    "role": "assistant",
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            }
        ],
        "usage": {
            "completion_tokens": 6,
            "prompt_tokens": 21,
            "total_tokens": 27,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 6},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 21,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_SONNET_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "anthropic/claude-sonnet-5-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-sonnet-5-5"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-5",
        "usage": {**object_value(ANTHROPIC_MESSAGES_RESPONSE["usage"]), "speed": "standard"},
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "anthropic/claude-sonnet-5-5",
        "usage": {**object_value(CHAT_COMPLETIONS_RESPONSE["usage"]), "speed": "standard"},
    },
)


CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0: Final = (
    "CAQSoggKEAgSGAI4AUIIdGhpbmtpbmcSDHAtt0k5pW+O+4p0yhoMaSOEZS5bpcu05veLIjDPL1g9WsQtCQvCTT+d7CtZXdj8Ky/U+qJXk5YK"
    "V+PIuWEZQeNKcaPTleGe9utaR6QqvwdoSvSgT9fVmK4SrR/XSTbPcPpCcRV84Y8g7ZDohrCzpb826nqiRF1A9tQ1K9OrlqiBEmG9ODXI3oy2"
    "ag915CwW8oJBjCWAmjmRvkQf64/0IOhqWEunbBPwdfCqqiRtbv1qnqaT2v+WfJeVd7Q72GMGVPjDpI8sZw+k5BoaczYZtJ+T0PbMMNXEwDG8"
    "q780JLCmcw5fByE+mX3cUX7SSoAehpwvvmd1/BkzZ7EQaWic7G759KgxzYRtBOiF8Mg9N/holW5GfDF3eBEhAH7JgnV1t+yY+oPy1LpzYGJb"
    "GP8gJryTIDRfJmEIX9LwrGjcO30rfGemRv/kzKy1PAY1oLB1jHY6jbO/uGYxZRJy51Sm2Byqj4BHUhZKEEV2GmKwxvr4CBYObD3dBF32FlxD"
    "pF4Xz6KuGGUx88ftC51Azp6ySLT/kOsVfqHcXYpH/RbO3BozdCg1AK3pceCljkGmlvZDEVgXZh66O41ZGi7Ku+KbvHADhfJ1dBYodZzNJg8F"
    "+MVcQLy4ZhAyfcxp91g6l46vjyEhLEoRNKwrg/dh3cavCsu0EBFQtUgd61U6Eovzyh1JOWDd5mnRE/rN4ISXWcOMKd8o05LZpzmoLkbnub8R"
    "DPV0LnPzMd+HHrDpMGoO79qDJU1MdiKhPKGacRP2GnA9Bv5T74r3Y6Zz3KO1tj9TtQ93aPQuiU5Te45T1aIzkNAemkDwuDN/8h/hd0CRCklk"
    "2XLb+7ZhQAINBc+yrwoDMq4+vB6y5qjsBBeOMGgWzyPvimWOt4VZczacLJRTKSocioZSYD+tJycCVbaeny41gTGPKicjI4CAji6MEcloNIVt"
    "G0bcQwPamtpDokxo/XKQL6W7sL37DQRU5UD+mNG9ntVMgQPb6EmC4boMq/EoEAEqbok0WwUwWhxPfN0EE87gtYUxavNx2/VQJuAVyM8tdKeK"
    "hvO8fy0G9d28tRO6yCFvbpKBYDuscZexVT8y5PLJOqVyqIdTYOG6pDDp8MyQ95mDtPHOpTLHo8XAsYtQlHi7qLKmkFx6BjuHu/r97FH2pdgt"
    "F2KT5CQmELeTJ1uXD/PsGN60qwONfsWD3fhrrP+rXo32utPzSNM6ndXNfSHHWwKUQ2YyJ3Z/aZCcDFW3e2FkjtcXuhzVL19h3tONpUDyXYOt"
    "BGecFGhVULxeQLMjhdK+6gibmoyjgQk/B/F7SO6SJjdvrtgwuKbOEYjSYJUC/49n4CE1gzNdtKdeI2qvYMyADizfeL15vU8mhdoFlOdlPCKd"
    "KY+uwXEHfI4/mRgB"
)

CLAUDE_HAIKU_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "anthropic/claude-haiku-5-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-haiku-5-5"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-haiku-5-5",
        "id": "msg_011Cg36zdxXCpWpnwgbTX1Ss",
        "content": [
            {
                "type": "thinking",
                "thinking": "There's a mention of a chat_completions client I don't actually have access to, "
                "so I'll ignore that and stick to my available tools. I'll proceed by reading "
                "validation.py, keeping in mind edge cases like zero, negative, and non-integer "
                "values before deciding what to examine next.\n"
                "\n",
                "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py` to see how `validate_quantity` treats zero, "
                "negative, and non-integer values.",
            },
            {
                "type": "tool_use",
                "id": "toolu_015ndrvU4VqqoMBzK35jt4TX",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 288,
            "output_tokens_details": {"thinking_tokens": 149},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "anthropic/claude-haiku-5-5",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read `shop/validation.py` to see how `validate_quantity` treats zero, "
                    "negative, and non-integer values.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                "name": "read_file",
                            },
                            "id": "toolu_015ndrvU4VqqoMBzK35jt4TX",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "There's a mention of a chat_completions client I don't actually have access "
                    "to, so I'll ignore that and stick to my available tools. I'll proceed by "
                    "reading validation.py, keeping in mind edge cases like zero, negative, and "
                    "non-integer values before deciding what to examine next.\n"
                    "\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "There's a mention of a chat_completions client I don't actually have "
                            "access to, so I'll ignore that and stick to my available tools. I'll "
                            "proceed by reading validation.py, keeping in mind edge cases like "
                            "zero, negative, and non-integer values before deciding what to "
                            "examine next.\n"
                            "\n",
                            "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                        }
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "There's a mention of a chat_completions client I don't actually "
                                "have access to, so I'll ignore that and stick to my available "
                                "tools. I'll proceed by reading validation.py, keeping in mind "
                                "edge cases like zero, negative, and non-integer values before "
                                "deciding what to examine next.\n"
                                "\n",
                                "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                            }
                        ],
                    },
                },
            }
        ],
        "usage": {
            "completion_tokens": 288,
            "prompt_tokens": 880,
            "total_tokens": 1168,
            "completion_tokens_details": {"reasoning_tokens": 149, "text_tokens": 139},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 4,
                "cache_write_tokens": 876,
                "cache_creation_tokens": 876,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0: Final = (
    "CAQSqAYKEAgSGAI4AUIIdGhpbmtpbmcSDBSDqizSHGEEWmpWOxoM4DGvp9vRY4pul7dSIjB07rrpoEV7n5wqYphj7CiaeVIq2s4AlZ2SwEWL"
    "xmrdDsZmUBGnz3qCIj9GC21mC5QqxQWhWTlPxM+tJt925MxVve4HmM6e+Gydxpty4kFx7Pk8nqlfDTooB3vyVOyto6ACj/sooxJ1BgEGJgOX"
    "z1cH1Y9TG8Y1ca6DiiVm5Gw+6W5/U2FSWZyejNWbykYLxCdMLiLgH3MlCi5SvfIiQR0wgyT/0/1JpM6nrSmPp+zODEqWpbwrCTcwW3g9jSbe"
    "Jvzfhr9pi6RZQj37dXkWzBDstK1La/HQoUSn/Zp8EMa8fjQOclN/VzQbAtbcfnhO+jJpQfmfWWC3UVoXFfSw86v+sX4/yBdZ+r7eXLB+dF8B"
    "2mEcsWQuCtWa/EBgFR+1Xwyfaqno9/LpFfmiN58IwiAvTwYVkiwhpoJBY6035QDcXQGZURB2eNEMzg4Ay3lY/bp/ElMQPvjKy58ZihDXGysB"
    "PPOinfZYNEeCyctJ9VC2957KTV2GlgNVxJ0No9KnZumvvbad4BdU9Bt9z2VsNahvwPVO+sHb2tNLJUsHpznIIoUfrdaEfdPI7r/UoCRt2KRA"
    "OO+ejBYkS/D7otJHkjt/1/wOhEFuSNGLZ9yIsSPtI/qFvklkpptEbVQWd8Hs3cwyhZXBoXkFLr7Lku86jFMj8JuErAerc0zgMPLVsUC1s48L"
    "mB5lt2xHuYhoqSYbAtRhLBS47t1YMpPf11bUFjRX72wS4jOb0ZMzXHw2G+yQfFhb+xHkUO4OKrDB3+x3GIbjOraTpmeYN6e9MydUuHJiZFzp"
    "wTmrNzfYqHN6nNugAjMBJiPDHOmHn4AzeMJEoNu+PU5B73q5Xi22x0AqOF/D0xFIeDQHhDwnqBfvrVIq+Z0JVuoAwVroAx8y9MiIz5YUPlnn"
    "N2njDJs7VfN6JIh/J7Ak+mfOgYt92Ofi7HcKAyg4INNwAp3a9lts21O6sBDugOfVr9VFWmASX/TQ/IelHuHHxNtDIgtOFRVLj1QY1iFAyXfT"
    "dzYcGAE="
)

CLAUDE_OPUS_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "anthropic/claude-opus-5-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-opus-5-5"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-5",
        "id": "msg_011Cg371jh5oo3SEfLpT5Eep",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll focus on reading the validation file first, around line 18, since that's "
                "what was specifically requested before looking at the tests.\n"
                "\n",
                "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "Next I'll open `shop/validation.py` around `validate_quantity` (line 18) to see "
                "how it handles zero, negative and non-integer quantities.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01Ew2u9E9j2mkT6RbwSw13uR",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 50},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 215,
            "output_tokens_details": {"thinking_tokens": 66},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "anthropic/claude-opus-5-5",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "Next I'll open `shop/validation.py` around `validate_quantity` (line 18) to "
                    "see how it handles zero, negative and non-integer quantities.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 50}',
                                "name": "read_file",
                            },
                            "id": "toolu_01Ew2u9E9j2mkT6RbwSw13uR",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I'll focus on reading the validation file first, around line 18, since that's "
                    "what was specifically requested before looking at the tests.\n"
                    "\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'll focus on reading the validation file first, around line 18, "
                            "since that's what was specifically requested before looking at the "
                            "tests.\n"
                            "\n",
                            "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0,
                        }
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'll focus on reading the validation file first, around line 18, "
                                "since that's what was specifically requested before looking at "
                                "the tests.\n"
                                "\n",
                                "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0,
                            }
                        ],
                    },
                },
            }
        ],
        "usage": {
            "completion_tokens": 215,
            "prompt_tokens": 880,
            "total_tokens": 1095,
            "completion_tokens_details": {"reasoning_tokens": 66, "text_tokens": 149},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 4,
                "cache_write_tokens": 876,
                "cache_creation_tokens": 876,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_FABLE_5_1_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "anthropic/claude-fable-5-1"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-fable-5-1"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-1",
        "id": "msg_011Cg372bGMBoXaSKUXjtQcr",
        "content": [
            {
                "type": "text",
                "text": "I'll read `shop/validation.py` around `validate_quantity` to see how zero, "
                "negative, and non-integer quantities are handled.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01XMSjzRvHCE753Wx4dU2Vxo",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 143,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "anthropic/claude-fable-5-1",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read `shop/validation.py` around `validate_quantity` to see how zero, "
                    "negative, and non-integer quantities are handled.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 1,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 40}',
                                "name": "read_file",
                            },
                            "id": "toolu_01XMSjzRvHCE753Wx4dU2Vxo",
                            "type": "function",
                        }
                    ],
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            }
        ],
        "usage": {
            "completion_tokens": 143,
            "prompt_tokens": 880,
            "total_tokens": 1023,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 143},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 4,
                "cache_write_tokens": 876,
                "cache_creation_tokens": 876,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS4QcKEAgkGAI4AUIIdGhpbmtpbmcSDIEo6PD6c7NNL315DhoMdA+IBSde2bQR4VboIjAzP0ih/AC6+K8nFYgN+oQFxYkgGNljYZudpzxM"
    "mtEdjmmUiOqChre0pMni61mmdw8q/gYq+IlQaUHaVkcFxGOV5xEGoW973uOdL6idqJSSHlEOoaJkFDfNse1moFUeCforZw8T+JxI4VssRtNO"
    "//nr1s0bKIkINbzHAEchNb5HWP8fSBPBEHZ0TjJsdd8l/U/uy/AeK7cVcl4vL/4Kx8uBeH/GjwoDDMTVmtknyRb9UmG8uZsBkv0Oy1vomY3x"
    "3ueL3a2pdzDuEZO34X0t6p7YHROUIIOJWVQmamQ6s46Oj0s4LnO9NLWgpnIownCtaK/yHq5yqqZCvGiWna0i7y08S294xRZUvv9xAUVSvbce"
    "ABFdKbyhQCf/4G47FIycSfPIp//PMiYOD890MwxBlnlj7nXeOx1mmXusLQhLbczS1riGrMDbg2zs8NEBLvJ6LEAb/0QEUTXxAoGyibNcGz/s"
    "jXclqMcYaP94btPJV3SEbLRn4Qdkxqao2uqUFo8FdOnqxhFKLixYHTjzUYbC8YJDAUXZIouDfA0grOy+SAbxkNxQmViGVfeW7YAvQfdJbZ5L"
    "dhkbDZpxNctptCwB96ip8u2iQPV5K24HqOK28+UZ80UO9uAOEv1gre8YQQcgy/oORa/a2A58BGT8K6vO1Vl9zXkodnKOQzlWLs0Kv6Iek7Sa"
    "sM2a+5aI5NUxOjqHHraVR9mnfVD+nB7aWKLPlgStAzMyOqc9utax+JJfE5kxkev4bBpb7HvrRe/aYXkdXubVWpUt4jp6m5i5tsqZ+OutDRcp"
    "ey5ryWTXD+aRKgbrBdaeqKJfWdSAsLIJVRMtKqdm0ytjlCbagQ/mQHL+2+INSh3Jjy4qUALBLedSufw6E8fOUg9FMIyLQM/BI9BbutU6AhFk"
    "yMQempTOalYGHaWuQVlOXPQYPXxfDdzOxW682r176/H+7rAJZfCYWzlSxKDqaPEMAPAa+iLhgseSlcxGtaxarf+lnYs5nx/s20Hicf+YCVt9"
    "ldHS8YxkZhT/bOTP1GnkXtlaLaXy8R4/hhL/U+43WAuCHel300ozyvCoVvfGM0M+ayZAY0KlAQJ5rALZntGmh33SRxRM6UMMuU0ILTr0L1Mu"
    "XAGPnRbCQBoe/WBI8WuQgWNXAfvsTawmgBqRXyeSE0Rnkw9R6epFbIAofIL2RmUUtX85rWMsWg3WgaHurbzsVV9hpxrHUXqm7ZtzIUbnEzGf"
    "suyMAzTgnoPj5UH2EGVvBxi7uiwA+mXknkwYAQ=="
)


CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "anthropic/claude-sonnet-5-6"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-sonnet-5-6"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-6",
        "id": "msg_011CiSSorjktQJg7Mu26rNgB",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll read the validation file first, as the user asked. The test file could be read alongside it since the calls are independent, but the request is to start with validation. Line 18 is where I'll begin, so I'll read a range around it and then decide which file to look at next.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py` first, to see how `validate_quantity` handles zero, negative and non-integer values.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01E9NC49sFXEV1272q629gSG",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 875,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 875, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 226,
            "output_tokens_details": {"thinking_tokens": 86},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "anthropic/claude-sonnet-5-6",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read `shop/validation.py` first, to see how `validate_quantity` handles zero, negative and non-integer values.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                "name": "read_file",
                            },
                            "id": "toolu_01E9NC49sFXEV1272q629gSG",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I'll read the validation file first, as the user asked. The test file could be read alongside it since the calls are independent, but the request is to start with validation. Line 18 is where I'll begin, so I'll read a range around it and then decide which file to look at next.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'll read the validation file first, as the user asked. The test file could be read alongside it since the calls are independent, but the request is to start with validation. Line 18 is where I'll begin, so I'll read a range around it and then decide which file to look at next.\n\n",
                            "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                        }
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'll read the validation file first, as the user asked. The test file could be read alongside it since the calls are independent, but the request is to start with validation. Line 18 is where I'll begin, so I'll read a range around it and then decide which file to look at next.\n\n",
                                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                            }
                        ],
                    },
                },
            }
        ],
        "usage": {
            "completion_tokens": 226,
            "prompt_tokens": 879,
            "total_tokens": 1105,
            "completion_tokens_details": {"reasoning_tokens": 86, "text_tokens": 140},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 4,
                "cache_write_tokens": 875,
                "cache_creation_tokens": 875,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 875, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 875,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "speed": "standard",
            "service_tier": "standard",
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS9wYKEAgkGAI4AUIIdGhpbmtpbmcSDLeoCqAUqkG6dQzbVxoMNOzT9Z1gr/xVVqcdIjAvxRJsRC8asSufwmmPynH7g2OK/OO5AiuyjjTH"
    "jT0UEX/Z69A79i7RYZ+GHnQfRlwqlAbyRMHI826IB2DCNl3QeW+zB+0tn1AaHxiVmuNDA1QCgTZS3Dhwj+y1Az9e7Ct1WVf2SxPAOwU+76Qm"
    "tS1vxub6FLg49chTeP+uT5ticcRslXYpvbGmGH8sdle8tY2mM9adJY6CWjoixJ0tbgh3sR3hrD2I7hJez7SyHT8AC+jbdPG9sFv7544rswny"
    "bbHmnnwL4kuOuo/LLclVcwUbLA2ZEUN7hq4ixFj1lNbHnplRBztKLTOO7QJCuP0OxNJudnJ6ki9gYAdyRRK7WoktQ8tn7ZQm1I4ylEbFq4Fr"
    "+hymN8+Zb7mpjtIqAYnaoL293EPo7vD4qMaO1IHC77f+AWOhF6KacfQSOjCf5/pyWQiCYa82TsJHua4vaia/6SVgh8pUKa/Awdl7QrzzziBX"
    "iuF9RbEh+9toDE1yRPx9vaO01kqUW+8zc18a+2R1km2OlrIc1EjLiQgxNuanL30AmVhQJLDFEicyZv0GSjijZAUEHaGHamHnyxaVE3bBzQBA"
    "Se8jkib0HLxuP3mbiuk2rKjxGrucdU3rRSEAC3WG6fYGii44RWj8SdRZqLIBpPQKnOdWADnjl5gGSAq1pGe9w5UZ61YmxcefUN/tBmn0d25m"
    "VxI+uLQ1ZABJmR65sVcAPLb995esDVe/rqU+adNo3W0pcjoiQOZ6s4m9u01gzbTj7zcmcwIUwV+28T+ivGg39aEpyS8WpmdnAhQTeSdcsFIq"
    "N19JkOe+2h72gGrJVZlDHH/Q7U96v0XQasEHag+9khIo7VwmB2oQRmAltAZoSnjywOzpbNSaXjwYj1CVhi5nWzIvqz5GDEUNzu0ws77UmxNR"
    "pTK73+lAx/e/fqv7Ll/qJ0nvwlDsOaRsHX5snIU4MPbCJyXg9Wq6XeBxn4waPc+SzNR3cctjZRF2sO1fyuCBpEGoZPvQdRxGCqO7pm4cUUPf"
    "FrEaLbw8x9xRKauACLMLp8lgAggAyW2oxvJxHgkY3JvHti8t2sca4CuXymLuIDhoyS93yTYomhMa5FZavWKvmJdzqy+sg9tEf0qLxmZh6xZf"
    "cxgB"
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQS/gkKEQgkGAI4AUIJbmFycmF0aW9uEgx+xLhS1VHD5HcIufcaDPSi9mLfaN1+sfjwliIwspj/XMXtX97VhkzTjBoia7wN8H609ravxyQp"
    "j1Wh1eWIAMltEbQoFVjPdtV6BKmFKpoJZSRa4PKK4LiKE/DGkK7Qzdlqi6EdIt0IksWgiBr6mlaGoqahL6tp1pDxmNzgSN0jTlOz0FQL/uEv"
    "olDAWFr1shlXW1MasD8+gaShXfhOayjojKd3M0GQgkVgZ6L5ncyvcvPQJPpeuwVQHfcb6M01VX1uIVTZ92nq6yTYRO7nWjtSvvZErPq2eYx0"
    "U1Q3FJSLTwWMIqGlm21aihrRtMitoXeqbfQlgF9bswBBgjocXtT9ZRzbrIQAYhC6pcjX7M9Ec+g3dyitHyNuwiWsZOv0cZPnBSs4c81mcMzF"
    "DWM8mgx3aQNh8YHMhOD8SRveWjjG4NveLJNIJf6arQp73veFNiXcpKNlcl1x6xKrG5Da7EWJomVWBdhsmq9Q9Pr79nJwZ7CgJWAPfpuN7PK7"
    "ZWgJ1BaXshMXMo/UYxckN7+nQmxpnVTFuaN5zYnuIsExqbb1L5wBHDiYwaOuMEGn7MTpcUlaFwlwprVkYuhN+dzYnUYEoDyJK71ihMg1lN6U"
    "YbTYr26ToHGK4kG16k10zTn6vMd8fet79DGAz/iY0+VavTJ3Q46clCepgAPvNJ/PdkNf28hF76AXaHk4euaoIMvidOu3DJtR+zsvoA5lVS0e"
    "SmOKF+GH44LvYBVg0eqQHudzIwb7lhhmnyiy5MiGOJENIpCiUtfsANwV5K9xLle2vFkkYAHRl/A8z1SHBrqrUhiIMPDUrbhhCe0dp7BoKZhT"
    "QM9RyH0DPG4v3XRVogimFob39K49swSHuMcTKub980pkgB1QpYdkCMuIJRViYrwf/+D5wst6LpELKM/UuN0HmGwTOBjLL9ENQR5FXqlNOuvK"
    "kcnQkWOgQpwlO1mEHqr3XkanQVAZuA4jmEVtQO8/C1n/NwOQPJ0Y/dE5M/AmLVem4Mr3qeZs6Ce8iltPxK3oF/Hf8H/5DYl3Ha70Ued07KvE"
    "AfQtWBvpBs3Y0FPeBxn94tcc0SNfggqlumpVpjyexTT90n4t/jbwG0/mLnsw/An7kGJLA52cPDcZSHd8xZfZPCZEENbcdbaMOKj20SYWb5jR"
    "HtTtIsKPKuc35V7KHbYie0BVQlb41mj42EfznkDx/RUEUKVBOBoQhHJl0SyX4OziV1rubk6XBHCpmbgcpeWZm06NQ+Q+Sr7Yc3tiKwIjkPAQ"
    "gTBEwZtIj/8L0ELDIkzeu5iMrTbIdJaATBRg7E8NaHPoVxov2wHh4xv0Ta35LBCIxTR8+MLYT5Zfi9XTyV3i40iR+LzUK9c/m8ubYVLKZhy4"
    "+JFf9VQell2sknu4U1i5cgxKpdu5oj5hs0jiJTKTJYdmmX1IPdMybQQlJXuKIVdEiXNpDOxIWOldnmXMzTvIMllQnV8Th/X0iULXWrfZzZbW"
    "IdiC0tislpvKbDpQcQ/4cW9oMH2DIY1RrUSRpC6EJxxjcYiJai7lMhguolFYg/T176TlFstYyNo/chFEIzrrjfuSc+I2vel+ZQe+Z4L5AIOj"
    "Zh8B27INhhCQboxnmC39HOP0SmCo6FUuhMcBLjD8rorzlHnrB8uiJvd9PjrLb42zzqA+fZG1yaZwfpIhrEYyN3wxii4YAQ=="
)


CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "anthropic/claude-opus-5-6"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-opus-5-6"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-6",
        "id": "msg_011CiSSobMoFARQgRGzKYVZz",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll figure out which file to open next and then make the call. Zero, negative, and non-integer inputs are on my mind too. The user asked for the validation file first, so I'll read that one now and leave the tests for later.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading `validate_quantity` in `shop/validation.py` next to check how it handles zero, negatives, and non-integer values, then I'll compare that with `test_zero_quantity`.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01DJgfhNnKTUab8spqFWxTJm",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 875,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 875, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 370,
            "output_tokens_details": {"thinking_tokens": 61},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "anthropic/claude-opus-5-6",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                "name": "read_file",
                            },
                            "id": "toolu_01DJgfhNnKTUab8spqFWxTJm",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I'll figure out which file to open next and then make the call. Zero, negative, and non-integer inputs are on my mind too. The user asked for the validation file first, so I'll read that one now and leave the tests for later.\n\nI'm reading `validate_quantity` in `shop/validation.py` next to check how it handles zero, negatives, and non-integer values, then I'll compare that with `test_zero_quantity`.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'll figure out which file to open next and then make the call. Zero, negative, and non-integer inputs are on my mind too. The user asked for the validation file first, so I'll read that one now and leave the tests for later.\n\n",
                            "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": "I'm reading `validate_quantity` in `shop/validation.py` next to check how it handles zero, negatives, and non-integer values, then I'll compare that with `test_zero_quantity`.\n\n",
                            "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                        },
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'll figure out which file to open next and then make the call. Zero, negative, and non-integer inputs are on my mind too. The user asked for the validation file first, so I'll read that one now and leave the tests for later.\n\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                            },
                            {
                                "type": "thinking",
                                "thinking": "I'm reading `validate_quantity` in `shop/validation.py` next to check how it handles zero, negatives, and non-integer values, then I'll compare that with `test_zero_quantity`.\n\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                            },
                        ],
                    },
                    "content": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 370,
            "prompt_tokens": 879,
            "total_tokens": 1249,
            "completion_tokens_details": {"reasoning_tokens": 61, "text_tokens": 309},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 4,
                "cache_write_tokens": 875,
                "cache_creation_tokens": 875,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 875, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 875,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "speed": "standard",
            "service_tier": "standard",
        },
    },
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0: Final = (
    "CAQS/QcKEAgkGAI4AUIIdGhpbmtpbmcSDIlokh+nG1ipyMlgrhoM8VgsQ1gvtMGDzC9lIjCqwl+zzaDNJXFNzH8vcJopDDozdBouGZ6btOVx"
    "F1JIDleSOYNCfmXYqQRHmhyEiosqmgc2tZn3vhV0GpGJPP3/Y1Z8ZmE51P1jxg9zZfyWB3FfniO44LFaGOx+SMXFbTFbUqilqqBfHkLbiSfu"
    "1rZEbQAemBrOja/Rh0SqbQmPjyrpMuiHzg0J18r7qO6dVxhDde/WRqwHn3q60YzCDBEaZPftf3Hq3kzxnAnbk1Vj5bFLjXt8ZULLt5eWqlYG"
    "7DWnf0KMkNsdtErP3Wb/jbYbAMj5FnGZv7pwyXuFMKb3DrRxdn6bIZ+4CNM63qnTDUkoBBU0mvlCpvBdlhHE0l5Yr/Wz8aeSRMO+u4qxENNN"
    "49aOHN32fauUx21Df/sR8yDiY0jH/qGxY4d5BzZLxVAHgYkV88bqbAO2QNpICUsrTUR44oIpQqUSxChM1R+tXEE0OB33by4tknkowYfZi3tH"
    "cs6aKTo2NR3wgtpWgWs5vbBzYM/1bt0F42sRvFgfGeScAFu76p7520NxdSQBW6tyFEFnbfuCYjsivoWVXEA3O42TfbgLlliHn6e4DPS72e5/"
    "xCGqP5x7n3tlbrUTBdk77ext3mSimTlzAnNLuP6QmyewZhDQVWD4m/MfUMbtbrfJv90IWwMWZ4IZuCZXBkWWfXE4iIiUzNbuavHx1TXlUlZj"
    "CeaGnYc4Qp/69t1e8EW8q06+RcCd1cInv0uum+6PvpRMzmaD1LYDwXjF5NgP0Cn9wuGRhjyiGf/TSgl4aCZl2V+D5Sfr2X6xmNEbOR3Z6F0w"
    "2UcL740CskizwcVCeXHR93Q/JDqNaMyNURyk4ZO65/lJEYeZrf/n5QylPlVJ/tz5ESATkkNoxA1jpZk0p3QrrBZnKLYCwDlFYkvZahCwDbfS"
    "CtqOjz0JDMXX/jr5nEbrFqzHwSyYARQYM5rrAAfCm/VpEPLOrkPSjHZD40K0mCPH9do8azZppC12O+qdSYsBOh+QE51AXw2qB3E8o1jPsWqi"
    "mJbGOSigYB0KI602mYbZu65XTeRmyJKuub+iE3stWsIF34wWeUagj4rjqHL5yadjFF11xO5OreBHkuljQX/0BiCYbmwN7mFylIodP2vxvDyW"
    "tbhxhgD2fF3b/97Pnsi0lICG+fnTV2akj4TH13VGM+4JGoQMUS03C0q2AzW94sMA/h5ciJzNuillQivVad5ZksFOz+bpa2cZrCl/WDwjmL6Y"
    "7vlL46UXgXPUK7CMbKM3DV3VOdL9vRg1jP7KlYr+C4c0NZrl3lJij+qHxj50d3nKmHDQOoktGAE="
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1: Final = (
    "CAQS2wcKEQgkGAI4AUIJbmFycmF0aW9uEgwL51stmi+qi0n2GTQaDKc+Cc3DI7KaILR4QiIw1qZ7pGab/8tkDyp2DsMzVKlNHwvTM+D9iTqy"
    "FuODY4TNg2tUSz14baHCi4qBf5pzKvcGlM7vtkP7l2vcNNJfghF73p8IfGvbinxujl6K3wdAt8PT3IUemMCne5rD7gXGz2Bmb83Jb/3SJYN9"
    "aY+WvbdiqAiYn3aVc/pnMWRkkYM0vWmFTpJb/1UGVzv9JjQLLPIM2+cYCElOkpEqC1CDqzTR+AZpmAdjYRTRMd9oF7ivHIf0jZvzgfw0Wl4l"
    "w13WtMGxZ/qTFIfyLKZlEMVBJB5co+VjeWAdxPWE8Imoh82KJhsjzzzgayySvPgu+ckcBB1LpyjdDa+ZMRg7AL/2xnIuLRgtNNLdrtunK+rJ"
    "m3nNW0suyF5XGZDfiiX36ErJJFJ1NgUwRqsUwlUg2KQcaZ976ST2W2D7/ZcNJhEFKZDRXbzCEaFiEOCeZIhizgNoNjJ19om8mcmZSf/PJXgp"
    "60lR3er4hBmCHuncOfeLOYhOvB0ZkqbwbWwOD79Z/MTs5lvF0mvCHS/0igDnP7gRyUWYKVgwLENP37TEuahJozy90Y507gsySpQTnvEE86tb"
    "WfjX+++S+w4Opz2ldHn60Yhrx3HnfB3EwdIJ69rlwz9jPt2wIhBzXUcd9YJKyD7XN/Qf8gEdaJn2lOOy2LZJa0CU+z9KHzRQvQuCS+lnD7uz"
    "vlSouTBk/mQRgSf2N4yriRD/HUPyk3QTIQmzo15CRMaf6zXYryPCFo8v88q94eyWwPNffilA3hVvYQdc9kVt5gg0g+yyjnZotNsOi3GbCaO+"
    "GBa8HsCYHTQ3sWArx38T4bQx63yZ5kfETYJuuBIgOMtSQXXsb3YVyj/DNXVAtEJE5py7HLuUA2QwJsVd5LkdKmCmF1yhBuXCPt2RlTd5y4kg"
    "c34aIfNOAhxK+CboXf4ntDicIRsXq9S0kkv9Pyrk64ndXpkC+qKP+d3aVTExbnls7z3cGysAzrfeZtOsM2sIPbvjxWKQ4zhNj2b4P8HhcFFZ"
    "UsBKxZaqOlnZpWbrNscfqnqaIPekIDFj4HBOS5OIdnDVzttOoEKUwZUN9JUFjt7W4DQ7fDpGBjCkduyUfXBMuce7oT2OteNpUOcI/FCCIxvg"
    "WURWG5NFjg9f/Z/tG7UxMuG2/Yi86j4x+/ezfB5aR2qAP8QWGi7PtIt9Sk2Jw5lXyjf/BZZ+9vJz570gBzNkRFFkFrBfqz3nPIMZAtgnABMd"
    "qJOFCtDr3dunbjBnI4p0Zd8ok1oYAQ=="
)


CLAUDE_FABLE_5_2_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "anthropic/claude-fable-5-2"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-fable-5-2"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-2",
        "id": "msg_011CiSSoN7564K2CFShaV5ph",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to read the validation file first, since the user asked for that one before anything else. I'll look at shop/validation.py, starting with the function around line 18 and going through roughly lines 1 to 60, using a read-only tool.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "Next I'll read `shop/validation.py` from the top, since `validate_quantity` is defined at line 18, checking for imports and helpers it depends on and how it handles zero, negative and non-integer inputs.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01GL5QG3N2aTWKz1gePuGjzd",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 285,
            "output_tokens_details": {"thinking_tokens": 104},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "anthropic/claude-fable-5-2",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                "name": "read_file",
                            },
                            "id": "toolu_01GL5QG3N2aTWKz1gePuGjzd",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I'm going to read the validation file first, since the user asked for that one before anything else. I'll look at shop/validation.py, starting with the function around line 18 and going through roughly lines 1 to 60, using a read-only tool.\n\nNext I'll read `shop/validation.py` from the top, since `validate_quantity` is defined at line 18, checking for imports and helpers it depends on and how it handles zero, negative and non-integer inputs.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'm going to read the validation file first, since the user asked for that one before anything else. I'll look at shop/validation.py, starting with the function around line 18 and going through roughly lines 1 to 60, using a read-only tool.\n\n",
                            "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": "Next I'll read `shop/validation.py` from the top, since `validate_quantity` is defined at line 18, checking for imports and helpers it depends on and how it handles zero, negative and non-integer inputs.\n\n",
                            "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
                        },
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'm going to read the validation file first, since the user asked for that one before anything else. I'll look at shop/validation.py, starting with the function around line 18 and going through roughly lines 1 to 60, using a read-only tool.\n\n",
                                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
                            },
                            {
                                "type": "thinking",
                                "thinking": "Next I'll read `shop/validation.py` from the top, since `validate_quantity` is defined at line 18, checking for imports and helpers it depends on and how it handles zero, negative and non-integer inputs.\n\n",
                                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
                            },
                        ],
                    },
                    "content": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 285,
            "prompt_tokens": 880,
            "total_tokens": 1165,
            "completion_tokens_details": {"reasoning_tokens": 104, "text_tokens": 181},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 4,
                "cache_write_tokens": 876,
                "cache_creation_tokens": 876,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "speed": "standard",
            "service_tier": "standard",
        },
    },
)
