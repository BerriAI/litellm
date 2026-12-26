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
    "CAQS/gUKEAgkGAI4AUIIdGhpbmtpbmcSDBguZbDlB+c0IXImWhoM9HFrhd/YqjKjRtVlIjBAIL3HLLTXepmbN5k2RtEvIUjv75f2"
    "aaNI2KkhKfzMXXevk6wqnD0mozb4jU8s/OQqmwUfABjPrjDu5f+LrZSkmGfCLS6y5d6719o6ItpGimibeWNWzgxnqgMIiCIiQRyW"
    "AsNfAw+DdirfVzKKbqRhSqK4vLcEY/Mjd1p3wVbnFpKKxyyloTq34FFUxUx3yGumuYw66PH6tuP0AUYOc1HtOT0OZoPvVJoBuT74"
    "Dxm6SbgGtvwBjVWgPpyVt1RF/dZ2nbzOvILke+ltLEMoW6er/USvpwRKz2ozTHe8P13uHIr/nHDwooFYKawfEyn7D1O9HhipdGT4"
    "vLQk2x6ZxyEPywcI5Bov5q5/mWKzLeLMOkPAIPSUgY3zLmk5nsik7YQLILjbhrWoYIN2KlxPypsVZIhBEiTnWWUR4Z1U/rKJhe8n"
    "asx1pSsNlFwNYFVteYlq0Cg5e3f+sjbZzbXWOlnTGCSO5UfDNVshMlkWaDDLJleW6RnNcpuDP+AqxCSWvA8Gj3EHG7RR1G/b5JSM"
    "SzYF1m1t/2NqunHJLbGMnJHK1kAMoI+tO1ggIGzgpNGf6HNbrDPw7AwRTB1j6aNJNElB62aiCFDROT4coeWNUEmztesOySzgf23B"
    "LGoIH2f2TDl+FKi5g0qJyXzDzVkd1uU1DI738YH9HcZl+hUhwppqD/9UVWxzYEpE4EnDtpXVk3D/qpagw7H49R6BlWny3JQ4C/Vx"
    "MsHa4WC6V3uOH7SQv8dSK5RtaXzkOBVH8wQT+N63LhYqC3t0CwrIvs9T03XAUsD+n+Z7BWBeZ7QNvhcxrNbJK66ALTAo8gTofi0y"
    "w7R4DAR+7N0l34huIVWQ9MbRvg58UgfxPujUHT9yKbMspHH3C5GRo3EEfoKU/wG9FlW4d6175RLeL3gZN55nF/CEWGB47Dz+s/h1"
    "tl7E6LE+BYXbf5aY6M57+x9uhUyrGAE="
)

CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "azure_ai/claude-sonnet-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-sonnet-5-6"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **{
            "model": "claude-sonnet-5-6",
            "id": "msg_011CiJr5oLDf8aBVrV9zWTvM",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'm going to read shop/validation.py, lines 1 to 60, first. Then I'll "
                    "decide whether the test file needs a look too, since the user asked for "
                    "the validation file specifically.\n"
                    "\n",
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "text",
                    "text": "I'll read `shop/validation.py` to see how `validate_quantity` handles zero, "
                    "negative and non-integer values.",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01212UibjegXL9UwWMZWrg63",
                    "name": "read_file",
                    "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                    "caller": {"type": "direct"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 4,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 875,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 184,
                "output_tokens_details": {"thinking_tokens": 46},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        **{
            "model": "azure_ai/claude-sonnet-5-6",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "index": 0,
                    "message": {
                        "content": "I'll read `shop/validation.py` to see how "
                        "`validate_quantity` handles zero, negative and non-integer "
                        "values.",
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 2,
                                "caller": {"type": "direct"},
                                "function": {
                                    "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                    "name": "read_file",
                                },
                                "id": "toolu_01212UibjegXL9UwWMZWrg63",
                                "type": "function",
                            }
                        ],
                        "reasoning_content": "I'm going to read shop/validation.py, lines 1 to "
                        "60, first. Then I'll decide whether the test file "
                        "needs a look too, since the user asked for the "
                        "validation file specifically.\n"
                        "\n",
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'm going to read shop/validation.py, "
                                "lines 1 to 60, first. Then I'll decide "
                                "whether the test file needs a look "
                                "too, since the user asked for the "
                                "validation file specifically.\n"
                                "\n",
                                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                            }
                        ],
                        "provider_specific_fields": {
                            "citations": None,
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "I'm going "
                                    "to read "
                                    "shop/validation.py, "
                                    "lines 1 "
                                    "to 60, "
                                    "first. "
                                    "Then I'll "
                                    "decide "
                                    "whether "
                                    "the test "
                                    "file "
                                    "needs a "
                                    "look too, "
                                    "since the "
                                    "user "
                                    "asked for "
                                    "the "
                                    "validation "
                                    "file "
                                    "specifically.\n"
                                    "\n",
                                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                                }
                            ],
                        },
                    },
                }
            ],
            "usage": {
                "completion_tokens": 184,
                "prompt_tokens": 879,
                "total_tokens": 1063,
                "completion_tokens_details": {"reasoning_tokens": 46, "text_tokens": 138},
                "prompt_tokens_details": {
                    "cached_tokens": 875,
                    "text_tokens": 4,
                    "cache_write_tokens": 0,
                    "cache_creation_tokens": 0,
                    "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                },
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 875,
                "inference_geo": "global",
                "speed": "standard",
                "service_tier": "standard",
            },
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQSzgYKEAgkGAI4AUIIdGhpbmtpbmcSDM7j5rlg/dFUcoNdghoM8bGH8sjarVwHjQR8IjBXaMBzRg/J5DweECeUVyGSPJKZmgWw"
    "tqOUiq7oBh3rhRFGG8pvrG5ImDybnkcq+igq6wVvfnFgxO/dtZ1VFhg3wE6izyNMEwIAR7tMGFVAnUE7X+qAG1PwVI9RowiX3QUm"
    "GyiC+VfC4+rHV3bl0UKODk1B9YcF3m23/NO4vLsz5Ku6MdDzwD5ts7SQ2sIh0bb0T3eLvO6We4tTPenBx6c4vvcI7jhzF8emVCQy"
    "6/P235JD3Sk57QLHIr4iCpDecEy3DhllVyUb24BCWyoIzx1lqIhfAHaerD8x6Xzehw2iMAMMyjX5P1SgJWK59Qd/9PIM4u0t/qct"
    "yRIHcUvP/jYueVEcdl700IBBwy9/Tf+Pi69l4MvXaZ+CVeBXKz4/5PmetmX7XjWgYuA6T4cT3+q4EmIFvwXZf3tAgA3Up4wN8h35"
    "gcFbQfGuaSO5hQWLD7O407sX7xh08KDwA4NMFYW8PpCQV3ab7iERXDZBYgUbOFpQqyrAsTyc+eqMQ41sD1IBt0RovKzm4XOGgmR+"
    "2KVB1w/14vGAAMv4XY+CGOHEp3JpvJ8cr7ZTukhAjBWq+vx3ZZ6S30loF1oivf14guIsfqQghbfH1XIwqXVKlXzvLe0MCTUx5izz"
    "+fZ2fhoVB9ze/T9NEYe8xFoCn5x8gmbShA1AYIZDPLaEtbMsB1emgHf+w7wzPuOt0f3QqA2IeOhYlk+U0YGq4GWP2ipZC8dGDguA"
    "gyIXWdBCBkfHiZQabdK2Ned5O/njctpcANezrhb/k399nR2pje+qNY+aA6cC3Gf9dcyjJSpEJWiQRETpPfD4sZxz1Z2QMYKqacnp"
    "NoYANnXFRgquVEEPAhLzInMmzPy8ZGWGALwIdLM55pWhs66bIVWFs9E7omrRIzqLRVHoMAfqrFhX3aWtpvwzCdH2YCRu9NvJpqcg"
    "RpI6bn8xra3DSdIBS+DT9PqPx8jVmGCfq3UsIrYppoT88WcONikJjgXU7c0EePSF64XYTptX2eDcJOZFKzgsSU07Ul5UAamjBTtX"
    "lKTCBuqYsZF1RLbY3Rtt7NL5Zfltvsnq08UYAQ=="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQS7QkKEQgkGAI4AUIJbmFycmF0aW9uEgy+9iOc6Tuh8dqEdDcaDJjT1abtrYUnN5HZHCIwOVfiMlSPhGRMizQKjj9qYRQ2mkHK"
    "Mob5ORpYAnIF0wC1B/RcAWFPNTbQNBPQSGoxKokJ7W138Pjnm4w5JCkeIy/9tmUtATBqFmzNMZ1EzNDVbtRqUSnvoM3dBIfl+SCD"
    "mvdRO4aBet6GtGYBJ46Zc15/RiUjkejc1i6aldpnEttk3+Hdc+jpSVZiaCmm2QueKadhWRqqJNTbVGEE+OQPFX9IyUPXnWKqPlQS"
    "qnJr2a1LA8IqnnHIiM4UvAmxAFImv+Ee+T4pD58nrt2hpbiVljxXE9b+H0oVS9y3sFx71zPUYLf/e9OYFbl7fYZ+yHU8tEMr9fmP"
    "TEdEv2VFDECloR2vNL7pu1SN7iOiDUda2Q7kEwqkNR71hU9SFV0z4tCIHOczf0ATjoNAJHJ5JSPcMC4u1JiBtO/jkwY89srxIN7L"
    "hHymL0oeBKWt2GyPZV6ltiFZPch/smoUG+PTE09Pfb1qP64Nfork9EvV50uppynP10b9ZTZhVWL2QscOFr3dHq04pyNJ1uRKps4P"
    "YpO06oI/PwOOIe9oosakp+oV2WBxOT2V/0AeKjXisCdxqSDNbT1Y0US0BlkaZuFB+RCpgeMtvEfip0gM84CwcexkChLGX+y9fF2I"
    "qHcYpFSGTkkcKHhLTpXDWoOKs5mffdiJyml0cMqMBWyTWVeSv1PuiQs0XAkz01gdMIhfbbzOUNCU4/UCxTMiA5ihoytGBvjTC5uL"
    "7ch3g4jgKvYPMeTfPFbTQBEa8DwhDjMNA4aTNJrRSr7NXG2CTirfBy84PQPCcvghxTTIRdri+xnDrI2H4X9TpQND5Fr6Levl3WV8"
    "pFQJQaUuvRWAmVPdN8WR+b+n2G5JAQ/++LhE8HRda9JkuIMhWph5rqr5TMCnYyLaI8k4ELkl2a+XY9lIPveppWqgHoHpgJKoXnOy"
    "KVIOQ1vjp4qMIjM2v5K7LrneyuuKH5fDCS5qF/ip4/36kG7q+suemQly+eGiiZWoiahdZyHj9TKH/lqKxdQvcIfytwXbx84wrTVw"
    "OeHpxXg3+xfD1d96G7s6cYjrcMDHfWz0afy3/yZyWmx/HwrRuQn/AzTv0hqb3DdVrCGO2dEetVesUF/nsS56cb91ViCKLMBKlus7"
    "jLVosrzrbP2mVe4+LNAvoD7+EXTjpRooLvxnw7yoRc01U2nRZ/Fg8DITllHHa4JN53uMfnypluR3GJT/iPRXaCjjEGuyi1e0pcNJ"
    "C+NuwZJu5S1Tvxp9hFBE2HdtUykkjTZPvQPkjcvrStPd12mj6Bv1E2wS5LZ18fiGf1I6B2rHCi2FSxMDLQSnJXOxEpDKLHmgqcuJ"
    "MTFOIbK7LAh/gGtAXIX01N+vE4lMWKt2EljHxpx7RKpK1jOgdjWnZJ8ZC2hYwEh3kFr26iletJiAe/09ysoC7o3AL+Af3DhUJrWZ"
    "GaaXw3zFam4A4RQcvNV4bw6IWpEX7qaKmQrUO81E7wrmNJg1b+BuP0gIh7Vfc/nvGO09TyYCUY3+ctr2B5ssdJNndrAMEFta5me5"
    "QWlOHs8Yb9gNFm458QcIlSrCebftOQYFEWDejqqlt9jpapZL2Pgu1VUy8uYXEaNoBGD0vkdU+aIIHbxE4XIM758vGAE="
)

CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "azure_ai/claude-opus-5-6"},
    expected_provider_endpoint="/anthropic/v1/messages",
    expected_provider_headers={
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "x-api-key": "synthetic-azure-ai-key",
        "api-key": "synthetic-azure-ai-key",
    },
    expected_provider_request={**ANTHROPIC_MESSAGES_REQUEST, "model": "claude-opus-5-6"},
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        **{
            "model": "claude-opus-5-6",
            "id": "msg_011CiJr77zfBwbmynToMKfiB",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'll read the validation file first, then think about zero, negative, "
                    "and non-integer quantities before picking the next file. Once that's "
                    "settled I'll say which file comes next and make the call.\n"
                    "\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'll check how `validate_quantity` in `shop/validation.py` handles "
                    "zero, negative, and non-integer inputs, so I know what "
                    "`test_zero_quantity` should expect.\n"
                    "\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01JJo2nMxkHYyykFcXB6SZdB",
                    "name": "read_file",
                    "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                    "caller": {"type": "direct"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 4,
                "cache_creation_input_tokens": 875,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 875, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 367,
                "output_tokens_details": {"thinking_tokens": 60},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
        },
    },
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        **{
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
                                "id": "toolu_01JJo2nMxkHYyykFcXB6SZdB",
                                "type": "function",
                            }
                        ],
                        "reasoning_content": "I'll read the validation file first, then think "
                        "about zero, negative, and non-integer quantities "
                        "before picking the next file. Once that's settled "
                        "I'll say which file comes next and make the call.\n"
                        "\n"
                        "I'll check how `validate_quantity` in "
                        "`shop/validation.py` handles zero, negative, and "
                        "non-integer inputs, so I know what "
                        "`test_zero_quantity` should expect.\n"
                        "\n",
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'll read the validation file first, "
                                "then think about zero, negative, and "
                                "non-integer quantities before picking "
                                "the next file. Once that's settled "
                                "I'll say which file comes next and "
                                "make the call.\n"
                                "\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                            },
                            {
                                "type": "thinking",
                                "thinking": "I'll check how `validate_quantity` in "
                                "`shop/validation.py` handles zero, "
                                "negative, and non-integer inputs, so I "
                                "know what `test_zero_quantity` should "
                                "expect.\n"
                                "\n",
                                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                            },
                        ],
                        "provider_specific_fields": {
                            "citations": None,
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "I'll read "
                                    "the "
                                    "validation "
                                    "file "
                                    "first, "
                                    "then "
                                    "think "
                                    "about "
                                    "zero, "
                                    "negative, "
                                    "and "
                                    "non-integer "
                                    "quantities "
                                    "before "
                                    "picking "
                                    "the next "
                                    "file. "
                                    "Once "
                                    "that's "
                                    "settled "
                                    "I'll say "
                                    "which "
                                    "file "
                                    "comes "
                                    "next and "
                                    "make the "
                                    "call.\n"
                                    "\n",
                                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                                },
                                {
                                    "type": "thinking",
                                    "thinking": "I'll "
                                    "check how "
                                    "`validate_quantity` "
                                    "in "
                                    "`shop/validation.py` "
                                    "handles "
                                    "zero, "
                                    "negative, "
                                    "and "
                                    "non-integer "
                                    "inputs, "
                                    "so I know "
                                    "what "
                                    "`test_zero_quantity` "
                                    "should "
                                    "expect.\n"
                                    "\n",
                                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                                },
                            ],
                        },
                        "content": None,
                    },
                }
            ],
            "usage": {
                "completion_tokens": 367,
                "prompt_tokens": 879,
                "total_tokens": 1246,
                "completion_tokens_details": {"reasoning_tokens": 60, "text_tokens": 307},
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
