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
    "CAQS6gcKEAgkGAI4AUIIdGhpbmtpbmcSDJnZiHuAWIB/yqOGFRoMagpTxcXsuebhV7WRIjDO+AvdG9zNji8lHuh4Rvb7qVVzWlf0y6vFTWPq"
    "9okeuIk0Gsl3FAi6A3+ps2IxDpMqhwfkOczjU7X1uiXqY8e3gB1ZlSlcf29T77UgxTkkSKVsN4cBsWBlTqs6ii7OqHXKLXWFE4QDr/DbP9fI"
    "ysunk93aexMu+ozuJ/nsjTRmCUp/kRbheFrJV1jNw4eBUJtMg29rm2/hDtYhf+BtKYQHZmwENojXu1B3f0cPsA5zfEJwt3b3UyD3AT+Z1A9D"
    "gJpTljh58E9AQC81xoTleqy1Fmz6mfk5AAS4iIpKXAm8QPq2z3KEiQRlYYVL6b0RNoXjdICXVOofrVpw7yv6oLqKt1jcqAT/uS7qULBOzyvz"
    "a6KewELXOWePZiUpRqndeI3ToAdmil1tUuWHZ4VeqG/NzpCYkODcybYi8nLP1ygqOvJ70M2x+ghPGUqiQ+O2z+cAcqHBwTDrasM1uULnZINR"
    "dpYQBl98xaOFgnR4FfoRBPpcvgRkSUiazMUF9wP51Bhvnmw0TfZzkraOGJBg2S3DgOStQ7BAPrQyvDRCNPHxvJm0gr9UB3UMfBj3/vaaFXqG"
    "X4DQZ7wvz2d8p+y+qgRdU9juc5JgRMrrkT+DIIXGR+J3m6M/BNZjFaSY/sAyhFQF/RK5rVMZkoZe25v5gQYntZCflSAuLu6xsFJt6gBPxs4/"
    "rtWoYDNQKC9vKKWipO8fqYfCSD5lMhFUEkbYH27RuGqzAJRe8KLC4hfW0pnNbiQQJFKJUSyfyOdl/9ekkQY+QNlMZvSwltrFW9sB7j8WOLzi"
    "ahox1cMN6KolAREkZuRZJZfyjHd4utlBQpyCzV7WsXJ4+qSarPA/IJL+1/Q+nHk0MZCNDnu3NwFcRfODuRwsYUR0a8wk90U6pBIvzDCHkQWo"
    "YYLIiM0fQgqnVMvJLLTOKEcETGG8FwUVHO46h+daR8UiC4HXR8j/Gtiag/6yRUDMsT+8vWhjKSlGXX9C3NHdXyaHzcc5YmQnHj77J6ulxQsc"
    "kP0eIlnkT0khlLUEPW/Fu2hKttZTBGsbGZrVy0NTALvtpFU26JtcrPqIG8yqo+Jz3CwIuRD4xSRtIpulI91ixMjpLX56rvbUB8Xc7hdlwLga"
    "XVpwFBk92MDhUpAp3MW0ogE8NPE4O2WTHlWkZLrUNRFsFSfdow3okC/9XelAHRyCyriokUUyC+hSS1oFQWEoaPbz7BVccSYPIynY/HcZnDv2"
    "fuSEi1PuZspFj7Pw64BrKZG04xCfG/smBjpRX7tm9IyypmIYAQ=="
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
        **{
            "model": "claude-sonnet-5-6",
            "id": "msg_011CiGxVcvkjfFTue56rbv33",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'm going to read shop/validation.py, starting with lines 1 through 60 since the file length is unknown, and explain it before moving on. The test file can wait, since validating the main module first is what the user asked for. The note about using the chat_completions client is just tooling, so there's nothing to act on there. Before picking the next file, I want to check how zero, negative, and non-integer inputs are handled.\n\n",
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "text",
                    "text": "I'll read `shop/validation.py` first. The search shows that `validate_quantity` starts at line 18, and I'll include the lines above it for any imports or constants it uses.",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01P9Mb2Fjh2YoFN5rahx4bpX",
                    "name": "read_file",
                    "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                    "caller": {"type": "direct"},
                },
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 4,
                "cache_creation_input_tokens": 875,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 875, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 262,
                "output_tokens_details": {"thinking_tokens": 106},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        **{
            "model": "anthropic/claude-sonnet-5-6",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "index": 0,
                    "message": {
                        "content": "I'll read `shop/validation.py` first. The search shows that `validate_quantity` starts at line 18, and I'll include the lines above it for any imports or constants it uses.",
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 2,
                                "caller": {"type": "direct"},
                                "function": {
                                    "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                    "name": "read_file",
                                },
                                "id": "toolu_01P9Mb2Fjh2YoFN5rahx4bpX",
                                "type": "function",
                            }
                        ],
                        "reasoning_content": "I'm going to read shop/validation.py, starting with lines 1 through 60 since the file length is unknown, and explain it before moving on. The test file can wait, since validating the main module first is what the user asked for. The note about using the chat_completions client is just tooling, so there's nothing to act on there. Before picking the next file, I want to check how zero, negative, and non-integer inputs are handled.\n\n",
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'm going to read shop/validation.py, starting with lines 1 through 60 since the file length is unknown, and explain it before moving on. The test file can wait, since validating the main module first is what the user asked for. The note about using the chat_completions client is just tooling, so there's nothing to act on there. Before picking the next file, I want to check how zero, negative, and non-integer inputs are handled.\n\n",
                                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                            }
                        ],
                        "provider_specific_fields": {
                            "citations": None,
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "I'm going to read shop/validation.py, starting with lines 1 through 60 since the file length is unknown, and explain it before moving on. The test file can wait, since validating the main module first is what the user asked for. The note about using the chat_completions client is just tooling, so there's nothing to act on there. Before picking the next file, I want to check how zero, negative, and non-integer inputs are handled.\n\n",
                                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                                }
                            ],
                        },
                    },
                }
            ],
            "usage": {
                "completion_tokens": 262,
                "prompt_tokens": 879,
                "total_tokens": 1141,
                "completion_tokens_details": {"reasoning_tokens": 106, "text_tokens": 156},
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
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQSkQcKEAgkGAI4AUIIdGhpbmtpbmcSDMUZuMhBqgWbxiYxlhoMbV5zmygJJkbtbTZFIjDWpr5SSJbQAEUeY+RYGnJIy2cSDNCe1aRSMUta"
    "N9G4RNkh1LWHiOoTNoneaVsDCf8qrgZqO1lk0VWIL6JUW4uRC9fnpK1sV3/QXIx3HfFjXKsGq67WXoc+eT0RQYcZkdN67+SBwFxP+teevSj2"
    "1zO+zthej0OyilxZ0mPpFRqQU4eTOl+vY1gL0RyjFJEwjhlBE5K1rfXANL8XIBV9vnfniMIsiAlWh5GoGjS5aSCBDUJmqfLMR6SFzc42zeDJ"
    "e0Kxc1Wj+wWiNOmA7XyESmHxggxorpUwejTuCGznSiN0XffsNxgCGZ0u9YiJwPfaQrwvUalWrh7bTZrDlIGThV2bzNMxjQVmvxQ4ApfEUeQ3"
    "yDs4RUPPHOrp2Byifp1tAa3mB+w3EyZc4yiNO27kpoD0o58arjf6XHIY3If/HbWN4ZU3Bvl9R1t76beOr6Y+iMkYCYZjHJ8MlXueT2CWit63"
    "Vwt3bORvmkDnM6q8FhvTKlfqmobR3DgsjAQVOWiMqVY5WorN53Urr/X/7fzjSQdSyWqnMVXyDsM1r3e3UBDtHjwJLN/IwQbvYZUJD+i60+fb"
    "0Xp43VQRPxRONPmmRmGuLr4YcZ1A1QIyRGtcAbloW1/bTqHdxSETTDmYkcR6nqZYeAVLX2riOpob7in3rxYfDa235an9d7UIufHhcTGsfJso"
    "TdSas8sgkOcNA8xuJ9VwTdEz/68iZShbL32pcrRiRm5VYeP9swj70xMRxvJK4FETYWYeoh/V+vBRhh6UahcSDvptqNby1TNxXYQflpeO/ZJN"
    "XioSMa9QJIgG26FnZKIxkzIekQI2laLUiucOjAMMtpKblAtY5T6Xk0E6JZPsSTGnBJFCKh+oxCQnRt5yeMKOHHpWys092UyVR9J3s70YxQHi"
    "0AvsdZKZCDma36R8oVXzhBOeVetYrh28CCr04xLwvWbBIMrlkLfecq3vHxCAdIuVm4oHgD1icw7VFfuxdKfHc3ERkxwOpla5i5Z8HWHpONc5"
    "U32e868OP7sUShniMkprIS4mPhnrVa2IrrN3Fa/ItA0PX4l+cesy+2dGaKANa0npNdO03ucN9Zh/hGlrYSX/NtgP04qMZZl43Z+vyXt65yH6"
    "ZAd09C2X4QNAtx6L8dxIcJ7Z2CuqmDADZgESGAE="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQS6QkKEQgkGAI4AUIJbmFycmF0aW9uEgxcG70eNd2MxVaqbfgaDOuIK5TiqbxQDIjyHiIwyQ3azwS8TiW+ACM5e+dgxEyyeE174symFn6C"
    "HrATGmlnptLH8n+43CAxBrHnq8goKoUJbj56EGZG30rfeMLwpocJTf5MOgqJnK7EhS89Uo6D+FCYDyJoXHEFkS9aWPXzDHLru41565ocfxI1"
    "67PGRF6prSq+ziEoh7fghNEwY5dp4CnJ7KnLs2u1V1Puq8QkSFvz4UdyYg+Qc+1TpzQOzw3nXfTZoc7E1LD/VnU7KyC0xGF8aLrZSINgfXU4"
    "SnnkuoyGad3zHONl0g5Icdia4hrGLhNX5pO/Jwzve4lvq8dwQKdjCHs2/nqQot0MhIEFVvmP7Bf+3u8FLUWwwAtQp9wZ+R8QTTycLN7FbfoY"
    "CPibPQOE+jZxtKvEek1t+Gj/QJRjiVvid6MJspvtDo7KYT6/9gXtx3f6o723vCfy0xEiYDB/S1cBXUp8GIwkRIaclW/FCHvS2hUFEHdFm8eU"
    "SJKhPF4PFzxFNZgxYY4dTnNO7HNI1aAIkh7RzXtmGR/Ntr5IYZNutPE51J9g8FwCel9aVa4GZ+BgqViCWUgT5wkGylgGtOa8qf1qaCsHkD5r"
    "GmxQxuN+dLdHa4Wnow9VgTXLHyh7UN+XMqEu3e2xQghpUxCAgqiLKVsrCtPq/h1OcrHg1o0LBGtyIvBncWRf1miENfYEfva1+BUPrHezve3k"
    "gX2RTBM/qAcXoEUVIDZE3f5l6GY/kxPCeq+BOce488hKzxMOItiZ0S7e9EDIG488Siz3OL0jBelPVP1BpmDO9KuwFqKpndyqJ67sbawkvxUR"
    "eeJQMengzRC4RWQ80NdE+VwCsgIJYv8KEVFs2r3x6k/iufDc9eIVI2eAmGSRH7+DuVKo/gtQO6OIYB7cC8hK9tHgE/eopylTrR05p5LV4k4j"
    "dXpAN+Q256KoPpBOzWWBR6vwVXTCRZqS4jaFMvXfg2BkG35pVP/8++CktcN/6mGGN7+nkx6KkRlBXuP2SCnaKio52P6NiB1Luhc9It6eiSiE"
    "UQAlYgZThQdi0Dmu6bAiKWGhq5XfOHmPltJVIClQbeNvGUQ9dOHQkNXbVz2e/Z285/R0pgxyMq5Rs/FjLeW62fZXO6btCXb+ZdMiPsGNTKMH"
    "vj6l+oQ1VmFP64kTHGoVQNO2sxgHsD4c3VIElWlofkKxLW8QbjT+aPKKoQgvkdrFlo5uO2p1V0U3wX2kp8Y3cjcrKnUya2o6kegtCo8sR4yW"
    "ua5t8mm+1oTd/t7+Bq6o4wJB/PTOHMTmYUW2X1oXt0+/HD4ZwnnnFmp9fqr5B1OcqmqfvtlUBQ8G1rtQX0bjxK8iahs3QBMDRzNP1rH+XkoZ"
    "kCPXxIwJlB1S/bYoBuw0MKlUsBmH8VNRdcnb5i6v+Scx+zeSZqnlE+amZjBintda0BTbmwu88CLU4WAE3+al0E9I2MC7VBNjKiFbrmmxPNYX"
    "kcguuQyjm0paApaNvxTuxiBfCU8DzZyLoxcZDf1Pla9TlLRzfu8T2pJYX45U2mW6p7RWCXtNoksBfwLHYFQLeiRBiYj77am7KSkSkYJfPkYL"
    "OVxEz5fhOYQoNz8PQyUDFxjfCbjNnW1C+hUXYXuEyeBW4HgLbq1W7+wWhD2XE1IYAQ=="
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
        **{
            "model": "claude-opus-5-6",
            "id": "msg_011CiGxVxdfwVmoF14E4V6Jg",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I need to work out which file to open next and then make the call. I'm also weighing how to handle zero, negative, and non-integer quantities. The user asked for the validation file first, so I'll read that one now and leave the test file for later.\n\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I need to check `validate_quantity` in `shop/validation.py` (line 18) for how it handles zero, negative and non-integer values, starting from the top of the file.\n\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01TQorX6oc5XpSvMgT8rBU3N",
                    "name": "read_file",
                    "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                    "caller": {"type": "direct"},
                },
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 4,
                "cache_creation_input_tokens": 875,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 875, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 354,
                "output_tokens_details": {"thinking_tokens": 66},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        **{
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
                                "id": "toolu_01TQorX6oc5XpSvMgT8rBU3N",
                                "type": "function",
                            }
                        ],
                        "reasoning_content": "I need to work out which file to open next and then make the call. I'm also weighing how to handle zero, negative, and non-integer quantities. The user asked for the validation file first, so I'll read that one now and leave the test file for later.\n\nI need to check `validate_quantity` in `shop/validation.py` (line 18) for how it handles zero, negative and non-integer values, starting from the top of the file.\n\n",
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I need to work out which file to open next and then make the call. I'm also weighing how to handle zero, negative, and non-integer quantities. The user asked for the validation file first, so I'll read that one now and leave the test file for later.\n\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                            },
                            {
                                "type": "thinking",
                                "thinking": "I need to check `validate_quantity` in `shop/validation.py` (line 18) for how it handles zero, negative and non-integer values, starting from the top of the file.\n\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                            },
                        ],
                        "provider_specific_fields": {
                            "citations": None,
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "I need to work out which file to open next and then make the call. I'm also weighing how to handle zero, negative, and non-integer quantities. The user asked for the validation file first, so I'll read that one now and leave the test file for later.\n\n",
                                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                                },
                                {
                                    "type": "thinking",
                                    "thinking": "I need to check `validate_quantity` in `shop/validation.py` (line 18) for how it handles zero, negative and non-integer values, starting from the top of the file.\n\n",
                                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                                },
                            ],
                        },
                        "content": None,
                    },
                }
            ],
            "usage": {
                "completion_tokens": 354,
                "prompt_tokens": 879,
                "total_tokens": 1233,
                "completion_tokens_details": {"reasoning_tokens": 66, "text_tokens": 288},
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
    },
)
