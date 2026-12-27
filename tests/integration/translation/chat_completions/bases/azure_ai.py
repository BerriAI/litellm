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
        "model": "azure_ai/claude-haiku-4-5",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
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
        "id": "msg_011Cg7uyAiPY51HN4rSYzQW5",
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
        "model": "azure_ai/claude-haiku-4-5",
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


CLAUDE_FABLE_5_TEST_CASE: Final = TranslationTestCase(
    scenario="agent_tools",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CODING_AGENT_REQUEST, "model": "azure_ai/claude-fable-5"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "content-type": "application/json",
        "x-api-key": "synthetic-agent-key",
        "anthropic-version": "2023-06-01",
        "api-key": "synthetic-agent-key",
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
        "id": "msg_011Cg3KumdWax5bBqBtNE1nh",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_013SS65unrdz97WLKGBouZc1",
                "name": "search_code",
                "input": {"query": "retries_remaining"},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_use",
                "id": "toolu_01TVCw5m95kexg5C2n728prK",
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
            "inference_geo": "not_available",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        **CODING_AGENT_RESPONSE,
        "model": "azure_ai/claude-fable-5",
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
                            "id": "toolu_013SS65unrdz97WLKGBouZc1",
                            "type": "function",
                        },
                        {
                            "index": 1,
                            "caller": {"type": "direct"},
                            "function": {"arguments": '{"path": "tests/test_retry.py"}', "name": "run_tests"},
                            "id": "toolu_01TVCw5m95kexg5C2n728prK",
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
        "model": "azure_ai/claude-sonnet-4-6",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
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
        "id": "msg_011Cg7uzQ1rtYRwCd9aeTyoF",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello! How can I help you?"}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 18,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 11,
            "service_tier": "standard",
            "inference_geo": "not_available",
            "speed": "standard",
        },
        "diagnostics": None,
    },
    expected_litellm_response={
        "id": ANY,
        "created": ANY,
        "model": "azure_ai/claude-sonnet-4-6",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": "Hello! How can I help you?",
                    "role": "assistant",
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            }
        ],
        "usage": {
            "completion_tokens": 11,
            "prompt_tokens": 18,
            "total_tokens": 29,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 11},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 18,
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

CLAUDE_SONNET_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "azure_ai/claude-sonnet-5",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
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
        "created": ANY,
        "model": "azure_ai/claude-sonnet-5",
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
            "inference_geo": "not_available",
            "service_tier": "standard",
        },
    },
)

CLAUDE_OPUS_4_8_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "azure_ai/claude-opus-4-8",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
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
        "id": "msg_011Cg7uyf9RNvQWkpJobt6JU",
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
        "model": "azure_ai/claude-opus-4-8",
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
    litellm_request={
        "model": "azure_ai/claude-sonnet-5-5",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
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
        "created": ANY,
        "model": "azure_ai/claude-sonnet-5-5",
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
            "prompt_tokens": 23,
            "total_tokens": 29,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 6},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 23,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "not_available",
            "service_tier": "standard",
        },
    },
)

CLAUDE_OPUS_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "azure_ai/claude-opus-5-5",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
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
        "created": ANY,
        "model": "azure_ai/claude-opus-5-5",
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
            "prompt_tokens": 23,
            "total_tokens": 29,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 6},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 23,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "not_available",
            "service_tier": "standard",
        },
    },
)

CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0: Final = (
    "CAQSwwgKEAgSGAI4AUIIdGhpbmtpbmcSDKfqwDliolwjkEk4/xoMbtopFWwu6m8MsKPLIjBYY7k/jbVLmSR7KHeAvyUV9jUyWBV6qdv+M9Uq"
    "JG7K7iHhxyzCRoLI+DsRvaqtq3gq4AdEnhxf+3y6bp2Gfgm19WyxAVxsc3BDwyrIOL2frop5j8DtwrGL7KwweKZcQ9Zm6R/VtGDH2r88PsxM"
    "g2oSgmYTBR0jEyaOxl4EwRllE3RfE8vkQP66TAx4RyCpbIGVB1lBXxdxVnFgzS8JQMaJnQ4jdXUdR8sH57heOUMuE2trGBVaKoDSWli2FtTw"
    "kDNHd99zv/b2cSZtIN7W/d/FuxRVzxlvuuFQO27y7pmaczsSldqKmCRtcGOb21RFF9u3I9eznIN8394JyQWIXEdWmnXuQL/7BKai2nD+R7No"
    "5gLT9gY5y1stqQZ8FPkbHxKnt9/WciUc5lyGz7uGJbUiEUYAFR0j41l8+3VXWpF4OV1aEQa2eHNATLpYJ8I3Wctlu2mcOm+096aak+BW1XXt"
    "vnkMSvBbM3JUElx5k5chZmfMUHFA32KuAj3VZ58lfnOBxGDE7gMNMVvxdAC/h7nRSrO6ICgMYYXy4kFkpVLZz6kH6K32cEAwl1pCPjxYIZVL"
    "OwrPXzjsQUqRpjekBFr1lx23oxR2fUId0EsFpPbJSZHjaN/amBsMY/g3iGFiPU3uQW7+Llvhb/OGpNwI3YtWxi3cTZkNdLaItCnl0QsJ6aFS"
    "D0oq0HcrKsIvcbMp05kz/rNFAGRBd5QrUthuh/CvYJUHosauz5OYrvRlzzKlsEVomzIkwVQw0ZrYhq0xZvwIRa7JbRoDadHL6uTNybKFCISX"
    "33IimEMVpkaMBEvygWya25H7pSK9OREbzV17rpS5cGBebOLKYjgZms7WhAERsyNm+gYIDcr+X5AGrOrz3qM/diknhnC5rNgbaO8w+JQl1i+D"
    "wrNXsCW61u+/KRI2Qf3ekaHG4fcETWz+Y1+JisK7WskmyihKAkexlLaxqyn5RisYGj9tKs4OpjCd1w4lhS6346ypK0ufsfyHjqfn7TVjIsVt"
    "posdTv+Wc3fTr7WDcmiJ+hBD/YxouCYYxS+hssBS/ut0QFfWH2dh0/2qGeNd70QqXEt+tbsopsrqpV2OZy9YE8VvLqZicNJHqbZTivXKsEFX"
    "YN4pnKv4X7ykWtCILbpbTZNg1iBa4z+T2fSFdAUJVgRFherqjCcD209AA4wj3UJewZX8nwX2Js1W/MRFrAIWzwwBI3x6eCq6OaaeXzSwUS9M"
    "I24Sk4o5rm9/czgj2Ottsq0Rmvsng/r3ZOpu8uKfjhxKmCSSQEE4ZZ7NBwLTOUVOcmBoeRfQbyjDKr7NYiaVuN7NlJw2NQbsyhAgqlD8IBpz"
    "Z0XczPP0u+uEKTIsVXcjAtHIjyx361hlCa1waGh5DqmWg7zhv2QenFwjBBgB"
)

CLAUDE_HAIKU_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "azure_ai/claude-haiku-5-5"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-haiku-5-5"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-haiku-5-5",
        "id": "msg_011Cg37MxTLdwH6PHKZXCEey",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read shop/validation.py next, keeping in mind edge cases like zero, "
                "negative, or non-integer quantities since the validation logic likely handles those. "
                "I'll look at the function starting around line 18 to understand its scope.\n\n",
                "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py` first. The search hit `validate_quantity` at line 18, "
                "so I'll start there and check how it treats zero, negative, and non-integer values.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01M68cqREYA4WqXBUK8rqcEq",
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
            "output_tokens": 324,
            "output_tokens_details": {"thinking_tokens": 167},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "azure_ai/claude-haiku-5-5",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read `shop/validation.py` first. The search hit `validate_quantity` at line 18, "
                    "so I'll start there and check how it treats zero, negative, and non-integer values.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                "name": "read_file",
                            },
                            "id": "toolu_01M68cqREYA4WqXBUK8rqcEq",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I need to read shop/validation.py next, keeping in mind edge cases like zero, "
                    "negative, or non-integer quantities since the validation logic likely handles those. "
                    "I'll look at the function starting around line 18 to understand its scope.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I need to read shop/validation.py next, keeping in mind edge cases like zero, "
                            "negative, or non-integer quantities since the validation logic likely handles those. "
                            "I'll look at the function starting around line 18 to understand its scope.\n\n",
                            "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                        }
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I need to read shop/validation.py next, keeping in mind edge cases like zero, "
                                "negative, or non-integer quantities since the validation logic likely handles those. "
                                "I'll look at the function starting around line 18 to understand its scope.\n\n",
                                "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                            }
                        ],
                    },
                },
            }
        ],
        "usage": {
            "completion_tokens": 324,
            "prompt_tokens": 880,
            "total_tokens": 1204,
            "completion_tokens_details": {"reasoning_tokens": 167, "text_tokens": 157},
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
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "azure_ai/claude-fable-5-1"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-fable-5-1"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-1",
        "id": "msg_011Cg37NcfzdXibtC3dWhVWi",
        "content": [
            {"type": "text", "text": "I'll read the validation code and the test together since they are independent."},
            {
                "type": "tool_use",
                "id": "toolu_01LxkeKf9WX9BVpiWrvfKUyc",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_use",
                "id": "toolu_0139NDXUipoVov5pyoTErFZZ",
                "name": "read_file",
                "input": {"path": "tests/test_validation.py", "start_line": 1, "end_line": 30},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 216,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "azure_ai/claude-fable-5-1",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read the validation code and the test together since they are independent.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 1,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 40}',
                                "name": "read_file",
                            },
                            "id": "toolu_01LxkeKf9WX9BVpiWrvfKUyc",
                            "type": "function",
                        },
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "tests/test_validation.py", "start_line": 1, "end_line": 30}',
                                "name": "read_file",
                            },
                            "id": "toolu_0139NDXUipoVov5pyoTErFZZ",
                            "type": "function",
                        },
                    ],
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            }
        ],
        "usage": {
            "completion_tokens": 216,
            "prompt_tokens": 880,
            "total_tokens": 1096,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 216},
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "text_tokens": 4,
                "cache_write_tokens": 876,
                "cache_creation_tokens": 876,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 876, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 876,
            "cache_read_input_tokens": 0,
            "inference_geo": "not_available",
            "service_tier": "standard",
            "speed": "standard",
        },
    },
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS2wYKEAgkGAI4AUIIdGhpbmtpbmcSDOwFbWYW6geg4bUJ3hoMrgpsanhhbJqIvWT4IjC1xmmtePLO5Ys3Eb7qndHhoXwlcs7IJW26S4KS"
    "7HQTFAF0C4db2zGNmwZSiE9V1qAq+AUjLfV0CsNCiflxGe/VQPqYlsVDT+I8NBAfUc8rS46B/fGigNOJdh+w8ZOrU+Ku5gP/WH+2F3DqlqvI"
    "YNfNVMrvp5pL28wQQQtxyhk4iYPWljCtTPUs/NCbyJ2rEcACHQaRe1Uht7HzB1RmcWVCXn5xrxwVuBXa+9PM5h+GvcbE+bNgDwi4Mrh+nsoz"
    "YrUfEz0wATex1Z8Lq/93tqAh0xUk1FMvFUrso0uiEi8S5abUB078YIr4geBMHHPAeNWDpaZ3s1Rzg1JQTwcCdO2T1TA+pQ+qL9/h2rydhJsf"
    "M+n9j9YQtaR+k4RabRaUXJ0lDRpOaa2qKvRhSjdpFqqFJk6FNYqlQO56SNfI9Z5nSvlXv6iynGSmD5VyFmhF8FtqVd9wdRn0sZ/r1Dx6WooW"
    "o7PT+bzwIKagAQmBx6CXI/n1PF/kUxDbFxmQ6EgLwSBHRDbUekV4UTRw7YnvxI380LzJI7EmzRCjw7yi9U0MKft1AHk/izlk5jJvuPJ9xtho"
    "lK3LpWfv3QqOfu2fI5trWJCQjVUJXTOGQl8JXDEoTg/yF3WB8V+ww+sRComIeoyYVTpVdPFL3w5e47rEWXYXQxeFHw7BAno8ZrGyBmHZwNwf"
    "w1fhUFKXWV/qpd2DdkXRmBSLhFqgmVI3zmuTWgW5tQn7UbdQTB6AQ1ZqyHt7Q39gsRA/YqW6eLuVhcMjfAhGpPnRRobCD9iHGvZbu0jQF87+"
    "JeWl7wjl0JVFJvVFzN46/4jaSX4jQG0r8R6t8c+uLXQbDoH5wUCyCwxT73TT4Pibn+bh4LmuMi7E3QIkHDZRW90qCfQshLl/nCk8pr6Mj5HX"
    "Jb4//lUOFqSK4hqK91oX05xKL/YimZV5b/Nm6XpNL6bI0xjujqSVPhj6+ueJmY9mC0R/kyEbsxDxMprb8L+lKZGZ8D4V/Lwa0WS5dk8C/USD"
    "Cyhee8ugGdtuqeEAClzjED88ttkE6jhdOSDLnIDX822SZwag5pMke+BE+vCTb8HHhETj08+MGAE="
)


CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "azure_ai/claude-sonnet-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-sonnet-5-6"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-6",
        "id": "msg_011CiSSrY3hbdgRKVcApbtqU",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to read the validation file and need a line range, since the match is at line 18, so I'll read lines 1 to 60. The instructions in the source also tell me to check zero, negative, and non-integer quantities before picking the next file, which I'll take into account as well.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py`, where `validate_quantity` is defined, to see how it treats zero, negative and non-integer quantities.",
            },
            {
                "type": "tool_use",
                "id": "toolu_014ZERHDJPwsJUKhFsG9czqB",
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
            "output_tokens": 219,
            "output_tokens_details": {"thinking_tokens": 72},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "azure_ai/claude-sonnet-5-6",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read `shop/validation.py`, where `validate_quantity` is defined, to see how it treats zero, negative and non-integer quantities.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                "name": "read_file",
                            },
                            "id": "toolu_014ZERHDJPwsJUKhFsG9czqB",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I'm going to read the validation file and need a line range, since the match is at line 18, so I'll read lines 1 to 60. The instructions in the source also tell me to check zero, negative, and non-integer quantities before picking the next file, which I'll take into account as well.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'm going to read the validation file and need a line range, since the match is at line 18, so I'll read lines 1 to 60. The instructions in the source also tell me to check zero, negative, and non-integer quantities before picking the next file, which I'll take into account as well.\n\n",
                            "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                        }
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'm going to read the validation file and need a line range, since the match is at line 18, so I'll read lines 1 to 60. The instructions in the source also tell me to check zero, negative, and non-integer quantities before picking the next file, which I'll take into account as well.\n\n",
                                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                            }
                        ],
                    },
                },
            }
        ],
        "usage": {
            "completion_tokens": 219,
            "prompt_tokens": 879,
            "total_tokens": 1098,
            "completion_tokens_details": {"reasoning_tokens": 72, "text_tokens": 147},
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
    "CAQSxQYKEAgkGAI4AUIIdGhpbmtpbmcSDDodUpDv3zAiBI9P8BoMwftMm5AxZrXJhqqWIjDQHcfI1t1cUHKnofOOI/YyjJ4EeMjeL/JdoyOg"
    "9gOvJ+Flk8HBQ4IvtRkDb07SUyAq4gWE2UDGMOR3CfrOJB/+3MOvOF8akBqARQ+UzUc4kfwA24zbGxCt7f/nuWNmUMnGvW61AAb7IY5g0e55"
    "bOih0P6vN40vuT+hGdyT9VXfj0YcYuUUpU3rwJvkUslBSjUO8E+o5Jrh2pXRDDHa+ks/btIRM+C063E9IGqUdHO3EgOAmFRkL/jcf/qWZ6RZ"
    "jYHI7y2UzVNK41dB5XMBobbSzSmr/CIBEK9I7Jz1R7KAMl4Pf/dtl6HaAVMOJeptD9zLf/REkccWgRxO/iTZ8omT0QTMPmosILL62hXvbDWX"
    "kv97wQ5xb/tS3aaCVZQJBqW0hCHVmo8JaDhcTxnJfzZLim+/g6itB1YQ5NXjz8bTT7OkKzG2Yeh9MgyqjQnWJROHHtcTSC1/YNCwA8DkGv7c"
    "SUuhxckLQojQNWSt8jCyEgOQ9Dwg0twH/DvZeqnnftmtbGEuGz+HjVJAK4lFlMhIGw6BqM38pvR0YwMiW5CMSiaFzulHgh4JunBLrHrlPIVH"
    "nP8AIbFk5ZVboFq3TD0hUAwn+xgD0Q22/utNoVBb2k8iUkVq+GKX3pk/5Tc5TIIt6EvB3QWrqBBnYAyAnFVh/KSezKPORvpOr/zMpEB+uM9q"
    "F+5uUM/ryU4joEfeVXf4miKPDMM9RDqWndr7I+oI3UaRekYVf9fBpENLq0EKHTv8KFZ3W+ZY0UyfLooDHj3zmh2vd+f6tc4osDeeoCWoiqH9"
    "H5yVvPkoUoWNudYcTRD4EfAWB8IV7TRJGBTFO2rV8s5/vx32fI1iYNnLloz9T7qmDq8OYrsQva/imDcWfhHtuWd3KYHDK3jxX3rxrUD+ZzFy"
    "iXMjS4iD/Ez5YmpbOWH40PAbLkTxQgMN6bhfg3YsKz9F2flun7L5stVm2tOXT1PUxo8YeNl5B8SVc0GXYyoOHEG+CI/1qDL0oGzl00knYyRA"
    "Lk+ycYtYTSC27QGlWGve/Er12T5pTjQ92Z2nEnXO6aMYAQ=="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQSkQkKEQgkGAI4AUIJbmFycmF0aW9uEgy2PGkG8FQY6XK1H9gaDPgqREUbGN3E9JZNLSIwoXLyxeuPY8xaWY9vkagJutUo2HWhh/fRTTau"
    "cKpWhjx7aB3j/MWJi1itWSmEwCkdKq0I0KGCGTS6cu+pkPFr9IsxJaACVw1hbl/EEeiCf+nQDB7/ckmjlqu6OY9ak0JThKDBHPeBeRDuDUc8"
    "tP/gBb4dQLu8HWdBeGkErz8Yief7ZYc9BCfjo+V5AaMhhL133DWzT1CzhNg1vEKHLDqHmp3J6u8+9YafweeQrnCH6SdBJ9Ot9LKlxk/edMkr"
    "4ovdQg65tgn361sIkmFcy74evAoBFKolN9u0MEhQDpno1Vj07dUy5A3V78Tt23QMbKIN2iYKDKEZRycSm2EqBZwGUfgeU1vUPMn8s9xpyqZ7"
    "w8pKrj3N4ouQtB2TxXQEfo+IwQZNvZPbB/QJRICliGbfW0VSCRJuXlQYlhP8gstqiCRKrFGhYM0wJwwkQFpEodY842tVS2jrv5G9JOrAzBcS"
    "/9pfor3Tp7TI1P32crdpRobz2qGkTpEpWZ2bySEGJinCGz0vRJL7iv1J2ZUnNfQvePZhbdyLhT/A9Uxxruy3a37P9kJbf9wUc7UvEHv9arwm"
    "6T+C2EUA5UINC069vG5Qu8YgVjouRwTmk1+WoTcyH/pjIM/atlvHaRX6D1bYO/kgEsquK1kgf13WrKaX9VDO+jKpIlJTlApem61xvc2pTZ2U"
    "Pn57TNA8jkU2vY6o7Sv/f92V852pTnAyZhyEkG9Q6kl+FAPTG59sBGgcqJkWhnvx1nmoXFkf/7717Zn4R8SjpsmC10lDVF7r+LksJ8cPkXmU"
    "iUb/pAGVAo8xYyBdsrpPRwQTbjKiNNmbPjslCER469fXprnmfccQQY6cg0JZJ8epV2tXi0mQmK9NLrzeoe6SMhFhC6UlySyLVOdmo4p5fGYm"
    "6njA9IfhK5RWydrOo4WM+iiZfZ9xiVf+zb8GskC+qRY6NSA64L8B+XhUm3HWp0XUKyfWN1Ym1gCXj1Bkhq84MCSKPrVc7oqA+BnB9CjbMztd"
    "oKXzUw+1Hz1O+T4RI0sPBra/jA2Qk4mIzhO8yCgEcxxbWuPhyzgh7lBNFjYJAaCnczH6beisD2kYxDZemFV891BGkxcvY8odcn2NQ801s67G"
    "rrb2WsaYdQxTvv1mCUXxig/x59Umh3vbOMNJNHHB0faQC9WEJo9/9kGi4ufKkZyBsTGXqvKZ6dHSUFXjp2WP8LwCO2WqGNjpbXYQ44/k4wXy"
    "cmrWPHHE0sMhpFbUHNvNY5WUoHekRxDru/vO+joQ73niOjK6pUqs03UlzAAwt+nRlWDWgd+Xcmym10zg50+/95VBj69yur9PyttxS8a4vXt/"
    "1n51CideMNK/N8pJ2nyELgdWSNwczGkeqf2UTiHU3JTUraU2hTwIo6khvcDB1gloJZ11JpqW/VE2/18Hi+qywHrD0wtCfWIj/vzdRnCT5vSc"
    "6CF/FaeKZscV9P/iKob4b89+rRdVWXyih2MPKSfLEmcSsvxXjVAGpRgB"
)


CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "azure_ai/claude-opus-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-opus-5-6"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-6",
        "id": "msg_011CiSSrCj6WfwNRQnETZtS8",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll pick the next file to look at and use a read-only tool, checking zero, negative, and non-integer inputs first. The user asked for the validation file to be read first, so I'll read validation.py, probably lines 1 through 60.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'll read `validate_quantity` in `shop/validation.py` (line 18) and check how it handles zero, negatives and non-integers, then compare against `tests/test_validation.py`.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_011zhqJtwB3QhuWZSPzJAv6r",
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
            "output_tokens": 352,
            "output_tokens_details": {"thinking_tokens": 65},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "azure_ai/claude-opus-5-6",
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
                            "id": "toolu_011zhqJtwB3QhuWZSPzJAv6r",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I'll pick the next file to look at and use a read-only tool, checking zero, negative, and non-integer inputs first. The user asked for the validation file to be read first, so I'll read validation.py, probably lines 1 through 60.\n\nI'll read `validate_quantity` in `shop/validation.py` (line 18) and check how it handles zero, negatives and non-integers, then compare against `tests/test_validation.py`.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'll pick the next file to look at and use a read-only tool, checking zero, negative, and non-integer inputs first. The user asked for the validation file to be read first, so I'll read validation.py, probably lines 1 through 60.\n\n",
                            "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": "I'll read `validate_quantity` in `shop/validation.py` (line 18) and check how it handles zero, negatives and non-integers, then compare against `tests/test_validation.py`.\n\n",
                            "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                        },
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'll pick the next file to look at and use a read-only tool, checking zero, negative, and non-integer inputs first. The user asked for the validation file to be read first, so I'll read validation.py, probably lines 1 through 60.\n\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                            },
                            {
                                "type": "thinking",
                                "thinking": "I'll read `validate_quantity` in `shop/validation.py` (line 18) and check how it handles zero, negatives and non-integers, then compare against `tests/test_validation.py`.\n\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                            },
                        ],
                    },
                    "content": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 352,
            "prompt_tokens": 879,
            "total_tokens": 1231,
            "completion_tokens_details": {"reasoning_tokens": 65, "text_tokens": 287},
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
    "CAQSpAcKEAgkGAI4AUIIdGhpbmtpbmcSDGJrOu1f/A8YgDXkSBoMTHTdirU0UNZGi05LIjB9AWi+LWBQIqYFfreGMd3oX8OAd3qcVPA7V9iK"
    "ebbwFXM36H+S413eacPC6oDQEUcqwQY8n7H+kxmNrXDfTzbUDuohAkE9EpuB6f7AsMultnlGr6pcXJXTgPmYicfqo0sy1JvND5Sq/B4eZQn7"
    "0/Einr6zBeI2zwKwMnoEZukqs3+z4QFCOI5WlokpH0pQD+o/fIEL9VZ2i1F7rSVPEPwfWP2xVKzsC6+CvRh4bH8lPDy1EmaBoMCwgJuscTa9"
    "4L+sSVWYntzWTHNDRQGy2r1xcw43M90D1qxidTTzqyrBiF95jMS1TFla1nwkUEJLcns1q+eay6BnOB2Tm0+c7Zjhz01uV1tiOQDV67K9AT5H"
    "gfGeBwjooSnJAYQdS1B9bC5JKzeIX/AAqhS1rfVyqbHswSg80kQIpmUfG7r5KO21b/J57UxeWfPPCU6Ov9SC+5Ii1ktj5uNEbOC3CzTaFXYF"
    "qPmPVGtTwhCrMZc2taqe+PVx25umF+dwoOXxwk7sxwSDa0vDHNypqYcZwyp22G9blncSWmcRIXi9vxYBfdjNcq7cnjL5pBnTqxvEVz+XBWAR"
    "IdISmw/xJLKh2PQLM5TKsYDfe4U2XkBwLD1SZ+UIbOeXDwlQU20fvjMuGQWw6r0WQ7+6UbxWpSQUGK1HOIzAylHUFIG9EKKcghqP30yqD4FQ"
    "nXVd5oSWUkI5a5IRkANYT6DYCJTMUrZAsp2CKgX4jCH2L50VUt9FptJxlv1Q3hmGLBYiQZgrKlFyGsOIUT+KoftTRLdxqGVr7NU4tWODm0+c"
    "8aM0swM753fxOqYv3LjlNIp/igThB9LuUehZ8LfTLrdvIifq3fj58Z9Q5S+QHBQk0Hm2srXrO+Id7B0H0dGBSXPYPsYkhL9XC2HJScX7MZjE"
    "Ug9IN2wbe4WrABQj2A5EI0vD4cATlOWO/SrIsb4ZG6lluNZXJcdXIYtrIWJ7T9g8al3Si4s+YrOclBlkLcgNOsBq1aNspZB/+/HQXrQmIuma"
    "Iv6n6Nze+tM9vXicrbF1H+Z5cXVr9vybGCPUwdp4C7Zrvg3YMkSYiBpcIzc4/NOKcw2ACNg0ZdhpnMEdfCFN3jkDd3XN7Hk+6rhrb0fhmjRd"
    "KqZDFbxjB2HUkizG/eHJzXvDc7FXp1hBg5yTCZyVX41Y5T5Z0rvhgi2uLtBRVRgB"
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1: Final = (
    "CAQSzwcKEQgkGAI4AUIJbmFycmF0aW9uEgy1Doa3L99DblO76D0aDCVBtwl6YVK7kcgUZSIw4nBtwy7UGecIsE+CpJj6asfepFfLeYVgXJDg"
    "aisah6EtRx2VGSDBt+Ga7MOBnLmKKusGyl7sPqiFpWuH0yYx8Ss37ilzO0vklFfc7n3ET43x6CddxPYy6dx86uiYWnWb9Mn5WwQSatlxCvG4"
    "LhUkOrvOWiqOVp2KAaII9cVbm0TxihhEIS7r0WdyCriqWrzqgKkiOmlwx8wcrrwt5V1flFfKCNpQ3Zhk0rvJXBpsfjtK1WueXhHlrWK2B6Q8"
    "8l7qAGGbyIFWpw98cvzskOdzNwLkSoYyjZVqBDAtrDOT1pBJs5BZoJXtf/YqePSLmbid++rOc0fJWgf2lOx8QYo3g9sz/+9T1bHA3C6tGd4D"
    "AlwPHvn2Yfd1Y6r911T8rKJerV/0GRvNspvyUA/iNkSqil66nSJDH0BNGgr7oSuTFuNWQWTpN6DKuFT9hDL7+EksG50WXwLVLIwtJQE0UwNy"
    "6xv60fHerRiCWj5PiTNXS4rr+/qN9hXufj1FdT25wKUw87iyYamh/LsaCmU095i7rHlu7nUthdbwbovNBfv34BFt4qVvc5L7lAhOTBZVjdBv"
    "IICVTGMVHceeSwipk3Pp1XxS/GWIJILIPQ/k41b1IAga6cAL64NBOzy5PLU9LQ/U5WMRzwNznxPyPB9YOR2KfrSMMfoGvqUOXS4AsbR5eNSz"
    "EHrm/P33//BrXi36gxs+Awsrd89lA4E9VOYuRAT31fUQ++znD3FzRPcKz7EpAyDvcItIxtsxRs+LaxfLXTOgxYM7SeA/P0bY3ZcvT+x98BOU"
    "RhyuCZSuBG78nUEhq8GfJMoRlJRZzTLu3wSH53InxN22oo5LG88cD1huRdpyFjfsW8iD0jSEKtyMUEahMSs/J7jKpuSSATphlTr5qS0hUmyP"
    "WVYEEN3UVoHEHsZnlq+1nd58yEtpXSrHfQf2Ac7RmmSOHp5zwYEDviTGQNaN3CUOOk5l1tm2pjgLzUGy72touC1AVKophWjLHW8RHZ04ml43"
    "4O9LWe/+HFpIkLA2FtO6jTiGDqiP+Q8iDJjEgtgLz13hy+tDVzgSsPpZhs9JHCBWS/pXYh4zumq9yRgtAS2YsgabgftWvQK2J8K9lEZhFjR4"
    "75lFuwxMoLgd1Ekj/ti+atL5HiX5ymL0CkkL1Hb4AzwWvm5ec/KThYXxot3n5MrDj8o20by6hy5X2yTrMWXGpHOcZmxcp26g7PneZIrFNO+Z"
    "juCDp/l5AqQYAQ=="
)


CLAUDE_FABLE_5_2_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "azure_ai/claude-fable-5-2"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-fable-5-2"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-2",
        "id": "msg_011CiSSqHHujYFTcS65gVJKn",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to read the validation file first, so I'll check its function near line 18 and pull lines 1 through 60 with a read-only call. The tests can wait, since the user asked for the validation file alone.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm opening shop/validation.py from the top, since validate_quantity at line 18 depends on whatever imports and helpers sit above it.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01CkkwUjCxbaZYUTHvzAxe7e",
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
            "output_tokens": 277,
            "output_tokens_details": {"thinking_tokens": 90},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "azure_ai/claude-fable-5-2",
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
                            "id": "toolu_01CkkwUjCxbaZYUTHvzAxe7e",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": "I'm going to read the validation file first, so I'll check its function near line 18 and pull lines 1 through 60 with a read-only call. The tests can wait, since the user asked for the validation file alone.\n\nI'm opening shop/validation.py from the top, since validate_quantity at line 18 depends on whatever imports and helpers sit above it.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'm going to read the validation file first, so I'll check its function near line 18 and pull lines 1 through 60 with a read-only call. The tests can wait, since the user asked for the validation file alone.\n\n",
                            "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": "I'm opening shop/validation.py from the top, since validate_quantity at line 18 depends on whatever imports and helpers sit above it.\n\n",
                            "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
                        },
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'm going to read the validation file first, so I'll check its function near line 18 and pull lines 1 through 60 with a read-only call. The tests can wait, since the user asked for the validation file alone.\n\n",
                                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
                            },
                            {
                                "type": "thinking",
                                "thinking": "I'm opening shop/validation.py from the top, since validate_quantity at line 18 depends on whatever imports and helpers sit above it.\n\n",
                                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
                            },
                        ],
                    },
                    "content": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 277,
            "prompt_tokens": 880,
            "total_tokens": 1157,
            "completion_tokens_details": {"reasoning_tokens": 90, "text_tokens": 187},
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
