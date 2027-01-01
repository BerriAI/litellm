import json
from typing import Final
from unittest.mock import ANY

from integration.translation.case import TranslationTestCase
from integration.translation.responses.templates import (
    CLAUDE_SONNET_5_5_THINKING_SIGNATURE_0,
    CLAUDE_SONNET_5_5_THINKING_SIGNATURE_1,
    RESPONSES_REQUEST,
    RESPONSES_RESPONSE,
)
from integration.translation.templates.anthropic import ANTHROPIC_MESSAGES_REQUEST, ANTHROPIC_MESSAGES_RESPONSE

CLAUDE_HAIKU_4_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "anthropic/claude-haiku-4-5",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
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
        "id": "msg_011Cg7v1CTrRytLeZfaZojBR",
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
        "model": "anthropic/claude-haiku-4-5",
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
        "model": "anthropic/claude-sonnet-4-6",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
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
        "id": "msg_011Cg7v1kr1sYXyQA143nsda",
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
        "model": "anthropic/claude-sonnet-4-6",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello! How can I help you?", "annotations": []}],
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
            "output_tokens": 11,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 11},
            "total_tokens": 29,
            "cost": 0.000219,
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
        "model": "anthropic/claude-sonnet-5",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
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
        "id": "msg_011Cg7v215mkRTDBRoPcerLf",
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
        "model": "anthropic/claude-sonnet-5",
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
            "speed": "standard",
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
        "model": "anthropic/claude-opus-4-8",
        "max_output_tokens": 64,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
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
        "id": "msg_011Cg7v1PgnYbGrw8eGpka6f",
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
        "model": "anthropic/claude-opus-4-8",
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
    litellm_request={**RESPONSES_REQUEST, "model": "anthropic/claude-sonnet-5-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-sonnet-5-5",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before "
                "suggesting a fix. Explain which file you need next, then call a read-only tool. "
                "Never change files. Use the responses client for this project review. Consider "
                "zero, negative and non-integer quantities before choosing the next file to "
                "inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-5",
        "id": "msg_011Cg32qrmyWNAPnHJhxBL3M",
        "content": [
            {
                "type": "thinking",
                "thinking": "The user wants the validation file read first, but since the test reads are "
                "independent, I can just include both in the same batch since it's "
                "effectively still prioritizing validation.\n"
                "\n",
                "signature": CLAUDE_SONNET_5_5_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'll check `shop/validation.py` to see how `validate_quantity` handles "
                "zero, negative, and non-integer values, and read `tests/test_validation.py` "
                "alongside it to confirm the expected behavior.\n"
                "\n",
                "signature": CLAUDE_SONNET_5_5_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01GYseiK8hh9QxfWJ6HbiAt3",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_use",
                "id": "toolu_01U3TuUTifkSBLVzyTFnbMN1",
                "name": "read_file",
                "input": {"path": "tests/test_validation.py", "start_line": 1, "end_line": 40},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 509,
            "output_tokens_details": {"thinking_tokens": 313},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={**RESPONSES_RESPONSE, "model": "anthropic/claude-sonnet-5-5"},
)


CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0: Final = (
    "CAQSkgYKEAgSGAI4AUIIdGhpbmtpbmcSDDNkbcUmfOcV76xw1BoM1d74UojfhlwUKXJRIjDruKpmF7Xkn4wU+s/jLhdQL1oTKBrwFivaGL2z"
    "2qnyjXgtCgYeYxa4syAiIlaJMkwqrwXgBL0q4FtZvicmkVAfs3GMC/MvUk3zJ5psHQWMfE+EYU436rT6+Xcoj47t9XgRI+Qs5vio51d6AvNR"
    "snONcWIVexutCBNKfDOcnBZwzcgr6xlR8+bvZI0a4kgGEkJzqUm5nkST8scZwMkJPsgk0Zrr8aDDcGGmtc161vfYqDIMq6+IpnOlib1Q/FA0"
    "gO2Trdo93xLjKvHUXbmSzXokO5x7s60ymFjVd6RzmoLStGgBwiMXElWT40WPh/T2tx2GtuYJ6EPuMOpIqzmI3pLbYplVdVBGdEhUL+wPD8gT"
    "mHbBq1Oz8cwSdUyRWBTMCgyZdMkuIw6lPFRAec/19JbDZQWQbnKCOmZK9YwicptzrbllIKqNjJTX4sww8MvMp69lMRxeFqM9tBnC7oIYevEg"
    "witiRyKsVfbQTfmexva4g1WenMsqKDub77WJPsbhN0ihuQvlLssmGtRLKh/C4waaaCTzqsj4mDO1UEnflUczRoQHF2fxlsQBVjMc0QcuICYL"
    "nwcc2ZL8zvL14sELhiSx2PvxjOIwNuEezF3w3uhS8o/9CSbfJnJL6lQ3lldTA8+WL+cvzN+73+9rTN89GRCJPGni52cMkuGV5ObB2dAyNsBi"
    "/WsPwiUetMhWeds/kP+Ct1cqagNuCTenGF+oKf0qNsvIPnWoc8a8YW9bxlEgQ9qBF0NXT26RkEE90Qsp4aseb/qmEDKxE2DMcdMwOru3CEvD"
    "xQNy07Dak3+tiSS63kRZwsRFbMTb42W98NrDXqq+sfyvMQarPJj/OmWExt9rna3Y+BlWNq0j82gUyCY4gzv4VHM/OyuhNcmNKDdDsgvSwub9"
    "wRSKmuC4LDAhrRMuTQ/cMZq1+ZyQHiuFvnsArZxCusQ5QxDjxRGsI+uMeWmkPY3TN1ofMSIbeWpyiwnsR8EYAQ=="
)

CLAUDE_HAIKU_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "anthropic/claude-haiku-5-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
                "Never change files. Use the responses client for this project review. Consider "
                "zero, negative and non-integer quantities before choosing the next file to "
                "inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-haiku-5-5",
        "id": "msg_011Cg3716ZuhZgb2YrqgDQVR",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll just read the validation.py file directly, starting with a reasonable range "
                "near the top of the file since no specific lines were requested.\n"
                "\n",
                "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
            },
            {
                "type": "tool_use",
                "id": "toolu_01H53znxFvBbuHPXNePjEhW5",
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
            "output_tokens": 167,
            "output_tokens_details": {"thinking_tokens": 67},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        "model": "anthropic/claude-haiku-5-5",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll just read the validation.py file directly, starting with a "
                        "reasonable range near the top of the file since no specific lines were "
                        "requested.\n"
                        "\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": json.dumps(
                    [
                        {
                            "type": "thinking",
                            "thinking": "I'll just read the validation.py file directly, starting with a "
                            "reasonable range near the top of the file since no specific lines were "
                            "requested.\n"
                            "\n",
                            "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                        }
                    ],
                    separators=(",", ":"),
                ),
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01H53znxFvBbuHPXNePjEhW5",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01H53znxFvBbuHPXNePjEhW5",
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
            "output_tokens": 167,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 67, "text_tokens": 100},
            "total_tokens": 1044,
            "cost": 0.000193025,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I'll just read the validation.py file directly, starting with a reasonable "
                    "range near the top of the file since no specific lines were requested.\n"
                    "\n",
                    "signature": CLAUDE_HAIKU_5_5_THINKING_SIGNATURE_0,
                }
            ],
        },
    },
)

CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0: Final = (
    "CAQSmwYKEAgSGAI4AUIIdGhpbmtpbmcSDAp614h0T9spOzVRohoMRXG5Q7QnUaybHmMQIjDVSvcKksTqmvoyviUgrnx25thBdpJEPfO61S1d"
    "hV+zrTe/1FP4+d14zYjlYEZ8Id0quAW5bhrtPXA2ESV73lWwlm/w+SYE+QsiZA9rbSOkSdKLTg37S3i/w+ad4VIFTr1iNoV8RfYZog2D3q69"
    "miBOF29U8ILsi+tUM66QNtGdGWDahlsimm+d/IMs+Ie4uP8OHr5X/bJ7NS2MJ407WhS1E+rYrmOce5lHOmhVPGzcL2EM+ToptZ84DR8N7iIq"
    "k9pP8CoQL7Z10aCTkG4r2tbdIup7RE3WXrsBHNbs+RAqF5LXbEpsQZaXLx71U1DpDffx6OZ3OSCw1tEcA4o2FDVFNv8CQO3wBnWqkZyjehqb"
    "sMarphzyvDxDO7T//sTTVM1593gEbLoRNeUne3bwtgdwoDPMXminh541bLo8vjo25kERKJedEUG/CDZqT16YziXqlSvzV/TgQeddzb2TLnJT"
    "LoYoXsmn8789+6nBPdIe3SQu1nhVP5XUgC0+dI/iKqbiuswuslOSx3ZuIEan3i/HZ+XflqXy4ewB0+5sLHbiwzmGEbrZcWl0wbebc2Da0LnY"
    "rgAQHqKH0vl4o3fGmaPMxcPml9RP4zG0KblC24o6acb0DYAFTSfblE3dKoMgZwPfiMijqiXriZQSuF5Y3VGY6CcWGQDi5kLzbFe5D2HA/nM4"
    "66bjH9VKvVsVglODnnDPQD84e9YM86EelbaxCQcNo9MrCpp7g0tWRvMEiAlfKo0W4hvsYaa2op3XMbHVlJeWJcoU/WPodcEnSEPl6/pz522X"
    "I/ItEKXeKIqs0VG9giw0pxuHB8+ig+8bn74Lezmw4LLHk67D2/PCVKLSqrIkHfE41ASdJSFAopc7YY8iovyAVdvUfm+7Vefmmphkx7C162Ze"
    "gVLS7mSAxuQCWsIlFyui50D75X8xEa2CdijsbrTvCqKIQHcywq8oLLGmDilMRs1DlnQiAWETjHvpzp3WEs9eZBi4tHPz5CMYAQ=="
)

CLAUDE_OPUS_5_5_THINKING_SIGNATURE_1: Final = (
    "CAQS0QYKEQgSGAI4AUIJbmFycmF0aW9uEgwL0nQCUkLBdQqyQ48aDBNdOXSFQIfQqDyzeyIwgBeYVWjfsySdPznFBTS6nfeLZiDt+L2EHka6"
    "Wp6pH2lO/ZVHd45V/Yy8qr0uX3xrKu0F3QlrjBy505vPXf94O0o7bPvrihxLhHnG9Wf14JgZfAXTqiM7kZxqRCJF2DlP2S4BzspQGIILMu+e"
    "gnizwTdKpM7I2XgSqV4ZnQRhjPgRVgQkQrbRfSRtfFWDTcJtz/Lp/2KQw6ijdj1tWc66QB8uNSkTStOlz1sseMaBWNOps0WK+vkJw6J+ZbZK"
    "dFdZSgNQ2Iwxl3Pys57YHUrqHaVi3NJVFK760EZeavxciDafSs+ZlTuzeghIy/iLQdSSeUhCl0pZE6SCkEWca+A02GewaHguZ9eRoGnCVsSw"
    "soQT3aeK7sUbas1sFDyWSvieJ0naBRUN6ae1QSBAWqYnsvEEx11wWcN/DB3SzjM5j48po9ov+wbeoBl2nex/iUVSfBBixe36nZ8Vt37dC6f+"
    "0wgw5DHVtiqFKYSH/b3owUf2RJuYUut7LPkT5qFm0mPlkCqSfZqpRwijVAmV0obs61IgrTVlmFq2igWs0rt9v5iuM7+zjI/DtLL6NgGaFgXW"
    "Oc8VjDsrHnUMCK0/QtHuC51aE8mqzw47i4wTQ3O5+/8F8ZJn0PkmxB2lZixCSZ42XhU5pqPiTAWjuXciwXzkCcJKz+CR2cl2gFWw3oQR1N6B"
    "f9Wlk3f6DrtPywDFDlY7piBz25k958iZDRvTYkleo8daA+DAWMXS+3k0doIpNBSQMoE67GCgqk3A22huvgYdCqlD142RbrdB7xlUviysajfB"
    "lbOFXNjs5Lp+v7UVPiNCDJwha/ZIZfmgp86OSKryKTRrBiMNZRv7v9xF5NyQhB+MzGG3pDzzhqYUlzpIE2vmAd4Hk3/T4X5WvIGW+Juv2U+r"
    "pHW59B5K/+2tF3VczG//CpHoB6R+8fNWTDp4Bx+l7v+Pep1lBvVG+XAZZHwaPxeXgaOZcUYs/SMdxYDBflXfvxusttZoXNiXJROZle/lIIeo"
    "fDbMvuc14FSkdLJ+N41d4et8zwXI5BcOxPIB7ryDVejwgF/F5kAMtnVdzQEYAQ=="
)

CLAUDE_OPUS_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "anthropic/claude-opus-5-5"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    },
    expected_provider_request={
        **ANTHROPIC_MESSAGES_REQUEST,
        "model": "claude-opus-5-5",
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before "
                "suggesting a fix. Explain which file you need next, then call a read-only tool. "
                "Never change files. Use the responses client for this project review. Consider "
                "zero, negative and non-integer quantities before choosing the next file to "
                "inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-5",
        "id": "msg_011Cg372KDhhjt1fiWYa1qCb",
        "content": [
            {
                "type": "thinking",
                "thinking": "Since the user asked for the validation file first, I'll start by reading "
                "shop/validation.py around line 18 before looking at anything else.\n"
                "\n",
                "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'll check validate_quantity in shop/validation.py to see how it handles zero, "
                "negative, and non-integer inputs before moving to the test file.\n"
                "\n",
                "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_0186wos82AWCLwkPWVeVegg8",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 50},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 228,
            "output_tokens_details": {"thinking_tokens": 130},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        "model": "anthropic/claude-opus-5-5",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Since the user asked for the validation file first, I'll start by reading "
                        "shop/validation.py around line 18 before looking at anything else.\n"
                        "\n"
                        "I'll check validate_quantity in shop/validation.py to see how it handles "
                        "zero, negative, and non-integer inputs before moving to the test file.\n"
                        "\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": json.dumps(
                    [
                        {
                            "type": "thinking",
                            "thinking": "Since the user asked for the validation file first, I'll start by reading "
                            "shop/validation.py around line 18 before looking at anything else.\n"
                            "\n",
                            "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": "I'll check validate_quantity in shop/validation.py to see how it handles "
                            "zero, negative, and non-integer inputs before moving to the test file.\n"
                            "\n",
                            "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_1,
                        },
                    ],
                    separators=(",", ":"),
                ),
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 50}',
                "call_id": "toolu_0186wos82AWCLwkPWVeVegg8",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_0186wos82AWCLwkPWVeVegg8",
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
            "output_tokens": 228,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 130, "text_tokens": 98},
            "total_tokens": 1105,
            "cost": 0.008941000000000001,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Since the user asked for the validation file first, I'll start by reading "
                    "shop/validation.py around line 18 before looking at anything else.\n"
                    "\n",
                    "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'll check validate_quantity in shop/validation.py to see how it handles "
                    "zero, negative, and non-integer inputs before moving to the test file.\n"
                    "\n",
                    "signature": CLAUDE_OPUS_5_5_THINKING_SIGNATURE_1,
                },
            ],
        },
    },
)

CLAUDE_FABLE_5_1_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "anthropic/claude-fable-5-1"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
                "Never change files. Use the responses client for this project review. Consider "
                "zero, negative and non-integer quantities before choosing the next file to "
                "inspect.",
            }
        ],
    },
    mock_provider_response={
        **ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-1",
        "id": "msg_011Cg3734Dqb6rpmJnPKii79",
        "content": [
            {
                "type": "text",
                "text": "Reading `shop/validation.py` first to see the rule behind the zero rejection, "
                "then I'll read the test file in a separate step since there's nothing to derive "
                "from it for the read.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01QKMW1txMKCm8oSZyEwo7wX",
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
            "output_tokens": 155,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        "model": "anthropic/claude-fable-5-1",
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Reading `shop/validation.py` first to see the rule behind the zero "
                        "rejection, then I'll read the test file in a separate step since there's "
                        "nothing to derive from it for the read.",
                        "annotations": [],
                    }
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 40}',
                "call_id": "toolu_01QKMW1txMKCm8oSZyEwo7wX",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01QKMW1txMKCm8oSZyEwo7wX",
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
            "output_tokens": 155,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 155},
            "total_tokens": 1032,
            "cost": 0.0187025,
            "speed": "standard",
        },
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQShwkKEAgkGAI4AUIIdGhpbmtpbmcSDHZE9Qd0JbziZbW4BRoMQVEt80YEHMbfL/L2IjB/cvF3cAy3WqZEiIFlnMB1pV8TRzPuSkcmHCZB"
    "7cWMCALdQKVskaA9eFGHr9jcLOsqpAiqBf+ICFmyMVEveu71yFsCo3pwJSfpDUkup+tBvCnTcxOmQZfFrkPNCDn4KPJIfdwie4kVz3yOvYY9"
    "vpfaxeFZA6QjG9uTZUQzyvXzBav1H5FHL7IxqpUnyy0QyaqYtNhLHVnbSgeo4LPCtrYr6X3mOz6aGu9CHmYs43d0g+bHEHmoJA6jL8GpKA0S"
    "Et4AQ+c/hroWI5qIoUE1PjVRCzjlz/6/a+fjPQrMteLvbvJE1HMab7f936sWFNAUCKwD3ZXETmTbrksct+HE2oy/+RmD2m6SFJBmhr2JYCpH"
    "GLWjBv1Bcn+6iBELT2HVMIZopM0nu+wG4DplDWv3ZnmO9NGeUmbGPAbOvenUBrMMH+n8OD1hy+nVPJXlYZWuMO+oIi0+XPEjZfdbipjoJ5Hz"
    "ZhNcsC+jORUabxhtlU0e6c6eFzjfj2+Vn/OptVWtnaYCPZWWZYS/om3AKwgnBNdS74wbi9X+LcvH1zlZeQTO7uNC9x8PKJBoHur0NyZgfP9+"
    "JW7r5sLTEZFA2JuCLzlK3PsKBLohNoqhOl6dPsvBI2feqvm5nA+sFLaZ9I7SXC0cKLHk6ciUSqLZuLr1Grn5v7WNtg3l1eb2XqOu/kB2Kv78"
    "7FczVI0lHmItSDu2tdYu0wDiLxdTC7fCoyg7gXiNeAh0qYqxKjlaHTKx5qJgrTFukSM/So57GYQQ4nf+9tDlgFIS3Yiq373iDgAIhx3/8b+d"
    "H8pqs6jylwBDmQP1Euqw4UKlowhw1PI5lzN4Cd+xpTbnAGVxKcRG8+WhO/bOuYAFjO0o/eKe2Nr/kLnERD/Ca/22pfnj2mgGl/KcXh/OP4FG"
    "5jmjLZM3vnHUvKP4VGe8VIRMRjK+d2Dm32n69sgPz69Gk79mWO82U02rP6nHZqmkFJS/3NXFyzqCLrRFYSGhXdLMfST9adI81pUMCORpgYF8"
    "dzh5tHSMNu2W2kQJ9T50KO6rmm75SzUFklV1n8s9X6V80mTQkciXHM9gWWss9F2aUyz5hneE1SY9NOJEZabyvAkMZS/96qP38v9/Lkw3lqa3"
    "bcOLr2NCjMPVPwFGL1aEbw1FkkHnKANEX1W1InGxiOirZLF96GfBUJUaxE1IiMzrQw/CUyvuc/ZfD7Gvqem/uvjrc4nFVBuSkUf4hxGiStKh"
    "hY1QK0sadiYjFPggdbl7fxR+0ZEdWAFrXLso3WFH2QsIoOncvxXr6ExKXuqCvdXxiiuyW5asF6hkTg0vrc3M3r7wdIOhHjACbyTuyELhPx4T"
    "AdQfDcnLAXz6/BHmGj/MEcr+8ykHy8WL9ikFP0gihpcsi2WZj068Orx1NWAmFORQgTxFmIGVHvU+RamNOahuZI0WzDm8T/aKlIxsk8HyGIWI"
    "SOrvgHuL+CFuSNg67Dz8M/rGU9ByD29ao2u6Cf3YGAE="
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQSzQcKEQgkGAI4AUIJbmFycmF0aW9uEgwlX2gvYhFPJ+2/dbYaDFSU3m1uTN5x2aun/yIw5nk5/RdJoSQISOFND7WTuTs5K64AW/DFA4uy"
    "rSuzO9ztIrJS9YBObkv6lLU+eF1FKukGnhT+yL4B6Ms4j7XnhoU1hMF9+VAAhvZAuMAwW02E1XOa7SXfd7ClxBQEHEc3+oqd4NP+iWwioItE"
    "QWaG91EanGrYqFPWy+IEO+AotQqhez6k1H7F1016PpSMJngaq4y23wDQjyOQf5oL3vi1kOt05UD8vdmM2eB2opdEHXMsvXu1azX0jZv6tkDb"
    "bTP8BG35ZPCgEIUfpGrSy2/KLy/xXEXM3IicyhWGB+0sDYMoiK+OWHY5Z0aLIpU6cCJD9stCPyBwdAduESgm9s6aaLx7+tjFwb1e5iPnMhaf"
    "joKMMTdXqJJ8wc/Jcb1HUHsvUSj+hNkvmlfiQOxo7iRntzeO/xVTtgVBPP8Q+lfWiPZXXKJV7P5wBBwMfPx4DouBvAQx34c7H3gQjIs93JDY"
    "HbpAHZDeL3c2gpOOTmgWpdaw2CCGvFbbcMPtdbWx7+ntV9zhXOmJCMyoy9bX7TToiJ8zQl1ZI7n0w3QjeF2hD6T7Yczn+MBHYCHmhCYN0Xs8"
    "7m87lZ3iqXaj5qtdPLM8sVR3f7/blqRua3qcH0WhHn7dIqoEnCX82eHDOtWEyth2FE5zoNXIbSR58W3NAcYC/3BTWHvOq05zbdeiPygR71sB"
    "2/oSu6cC3NqN8RJKoqwG5Qb+QrVApvh4G3Gj9S3TDH1+hJZpBTEC1GEc+LZC/QSZ+cF8hgSmHuHoN2OodHrzHJ+8St7jcL2fkbIxh2Z688s3"
    "rQUJDoVI19FDi0QvCjgg70w7fRQ1NWi6p/VXShGgxF8STC+p8Qz4ANm6/cg1LWCr+r1FvrLU1y/Gio8P4YQbSTV/ror7jITymFlwoaEIDwK0"
    "AqNqDsEUpli3gT8kpt5idRWc5T1MLJCtV8OKIpoeCXKibCtyQcZOkXD0Q6NLfgsDTbIq1O1/uGUo22OYKyix1dtueBTkwFhE2tqLIuhPIDze"
    "YEGpjS45VcACwkWVKNSK/CTc+2vq0KV7MX3Zl49/uhPejc4uOI2aoTpOnXnUdWAbCK7YbjLjxM1h4Hmr+XvmKHKhhDM4lSZy117vHEWOAALB"
    "7QPGFOkrglWXemFli1xPh09MrG6badv4WDsKEHZlN+Kkdu19yGxYQdRHa8Y/Tqkqlf1YfAi+Ggtvn0CgTECurbZxWK6tT1t7SNwZZ5seYvYC"
    "Pb+2zUkrGAE="
)

CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "anthropic/claude-sonnet-5-6"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
        **{
            "model": "claude-sonnet-5-6",
            "id": "msg_011CiGxXt9biqWtwL4U8QGpn",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'm going to read shop/validation.py first, since that's the file the user asked for and it's where line 18 sits. Before picking the next file, I want to think through how zero, negative, and non-integer quantities get handled. I'll keep the read to the start of the file through about line 60.\n\nStill unsure whether rejecting zero quantities is intended behavior or a bug, so I'll hold off on judging it until I've seen the code.\n\n",
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": 'Next I\'m checking shop/validation.py, where validate_quantity lives, to see how it handles zero, negatives, and non-integers like 1.5 or "2", including whether a type check runs before the numeric comparison.\n\n',
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1,
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01Km7KWr758ZN6CTefDBozBs",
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
                "cache_creation_input_tokens": 872,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 343,
                "output_tokens_details": {"thinking_tokens": 166},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        **{
            "model": "anthropic/claude-sonnet-5-6",
            "output": [
                {
                    "type": "reasoning",
                    "id": ANY,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I'm going to read shop/validation.py first, since that's the file the user asked for and it's where line 18 sits. Before picking the next file, I want to think through how zero, negative, and non-integer quantities get handled. I'll keep the read to the start of the file through about line 60.\n\nStill unsure whether rejecting zero quantities is intended behavior or a bug, so I'll hold off on judging it until I've seen the code.\n\nNext I'm checking shop/validation.py, where validate_quantity lives, to see how it handles zero, negatives, and non-integers like 1.5 or \"2\", including whether a type check runs before the numeric comparison.\n\n",
                            "annotations": [],
                        }
                    ],
                    "phase": None,
                    "encrypted_content": '[{"type":"thinking","thinking":"I\'m going to read shop/validation.py first, since that\'s the file the user asked for and it\'s where line 18 sits. Before picking the next file, I want to think through how zero, negative, and non-integer quantities get handled. I\'ll keep the read to the start of the file through about line 60.\\n\\nStill unsure whether rejecting zero quantities is intended behavior or a bug, so I\'ll hold off on judging it until I\'ve seen the code.\\n\\n","signature":"CAQShwkKEAgkGAI4AUIIdGhpbmtpbmcSDHZE9Qd0JbziZbW4BRoMQVEt80YEHMbfL/L2IjB/cvF3cAy3WqZEiIFlnMB1pV8TRzPuSkcmHCZB7cWMCALdQKVskaA9eFGHr9jcLOsqpAiqBf+ICFmyMVEveu71yFsCo3pwJSfpDUkup+tBvCnTcxOmQZfFrkPNCDn4KPJIfdwie4kVz3yOvYY9vpfaxeFZA6QjG9uTZUQzyvXzBav1H5FHL7IxqpUnyy0QyaqYtNhLHVnbSgeo4LPCtrYr6X3mOz6aGu9CHmYs43d0g+bHEHmoJA6jL8GpKA0SEt4AQ+c/hroWI5qIoUE1PjVRCzjlz/6/a+fjPQrMteLvbvJE1HMab7f936sWFNAUCKwD3ZXETmTbrksct+HE2oy/+RmD2m6SFJBmhr2JYCpHGLWjBv1Bcn+6iBELT2HVMIZopM0nu+wG4DplDWv3ZnmO9NGeUmbGPAbOvenUBrMMH+n8OD1hy+nVPJXlYZWuMO+oIi0+XPEjZfdbipjoJ5HzZhNcsC+jORUabxhtlU0e6c6eFzjfj2+Vn/OptVWtnaYCPZWWZYS/om3AKwgnBNdS74wbi9X+LcvH1zlZeQTO7uNC9x8PKJBoHur0NyZgfP9+JW7r5sLTEZFA2JuCLzlK3PsKBLohNoqhOl6dPsvBI2feqvm5nA+sFLaZ9I7SXC0cKLHk6ciUSqLZuLr1Grn5v7WNtg3l1eb2XqOu/kB2Kv787FczVI0lHmItSDu2tdYu0wDiLxdTC7fCoyg7gXiNeAh0qYqxKjlaHTKx5qJgrTFukSM/So57GYQQ4nf+9tDlgFIS3Yiq373iDgAIhx3/8b+dH8pqs6jylwBDmQP1Euqw4UKlowhw1PI5lzN4Cd+xpTbnAGVxKcRG8+WhO/bOuYAFjO0o/eKe2Nr/kLnERD/Ca/22pfnj2mgGl/KcXh/OP4FG5jmjLZM3vnHUvKP4VGe8VIRMRjK+d2Dm32n69sgPz69Gk79mWO82U02rP6nHZqmkFJS/3NXFyzqCLrRFYSGhXdLMfST9adI81pUMCORpgYF8dzh5tHSMNu2W2kQJ9T50KO6rmm75SzUFklV1n8s9X6V80mTQkciXHM9gWWss9F2aUyz5hneE1SY9NOJEZabyvAkMZS/96qP38v9/Lkw3lqa3bcOLr2NCjMPVPwFGL1aEbw1FkkHnKANEX1W1InGxiOirZLF96GfBUJUaxE1IiMzrQw/CUyvuc/ZfD7Gvqem/uvjrc4nFVBuSkUf4hxGiStKhhY1QK0sadiYjFPggdbl7fxR+0ZEdWAFrXLso3WFH2QsIoOncvxXr6ExKXuqCvdXxiiuyW5asF6hkTg0vrc3M3r7wdIOhHjACbyTuyELhPx4TAdQfDcnLAXz6/BHmGj/MEcr+8ykHy8WL9ikFP0gihpcsi2WZj068Orx1NWAmFORQgTxFmIGVHvU+RamNOahuZI0WzDm8T/aKlIxsk8HyGIWISOrvgHuL+CFuSNg67Dz8M/rGU9ByD29ao2u6Cf3YGAE="},{"type":"thinking","thinking":"Next I\'m checking shop/validation.py, where validate_quantity lives, to see how it handles zero, negatives, and non-integers like 1.5 or \\"2\\", including whether a type check runs before the numeric comparison.\\n\\n","signature":"CAQSzQcKEQgkGAI4AUIJbmFycmF0aW9uEgwlX2gvYhFPJ+2/dbYaDFSU3m1uTN5x2aun/yIw5nk5/RdJoSQISOFND7WTuTs5K64AW/DFA4uyrSuzO9ztIrJS9YBObkv6lLU+eF1FKukGnhT+yL4B6Ms4j7XnhoU1hMF9+VAAhvZAuMAwW02E1XOa7SXfd7ClxBQEHEc3+oqd4NP+iWwioItEQWaG91EanGrYqFPWy+IEO+AotQqhez6k1H7F1016PpSMJngaq4y23wDQjyOQf5oL3vi1kOt05UD8vdmM2eB2opdEHXMsvXu1azX0jZv6tkDbbTP8BG35ZPCgEIUfpGrSy2/KLy/xXEXM3IicyhWGB+0sDYMoiK+OWHY5Z0aLIpU6cCJD9stCPyBwdAduESgm9s6aaLx7+tjFwb1e5iPnMhafjoKMMTdXqJJ8wc/Jcb1HUHsvUSj+hNkvmlfiQOxo7iRntzeO/xVTtgVBPP8Q+lfWiPZXXKJV7P5wBBwMfPx4DouBvAQx34c7H3gQjIs93JDYHbpAHZDeL3c2gpOOTmgWpdaw2CCGvFbbcMPtdbWx7+ntV9zhXOmJCMyoy9bX7TToiJ8zQl1ZI7n0w3QjeF2hD6T7Yczn+MBHYCHmhCYN0Xs87m87lZ3iqXaj5qtdPLM8sVR3f7/blqRua3qcH0WhHn7dIqoEnCX82eHDOtWEyth2FE5zoNXIbSR58W3NAcYC/3BTWHvOq05zbdeiPygR71sB2/oSu6cC3NqN8RJKoqwG5Qb+QrVApvh4G3Gj9S3TDH1+hJZpBTEC1GEc+LZC/QSZ+cF8hgSmHuHoN2OodHrzHJ+8St7jcL2fkbIxh2Z688s3rQUJDoVI19FDi0QvCjgg70w7fRQ1NWi6p/VXShGgxF8STC+p8Qz4ANm6/cg1LWCr+r1FvrLU1y/Gio8P4YQbSTV/ror7jITymFlwoaEIDwK0AqNqDsEUpli3gT8kpt5idRWc5T1MLJCtV8OKIpoeCXKibCtyQcZOkXD0Q6NLfgsDTbIq1O1/uGUo22OYKyix1dtueBTkwFhE2tqLIuhPIDzeYEGpjS45VcACwkWVKNSK/CTc+2vq0KV7MX3Zl49/uhPejc4uOI2aoTpOnXnUdWAbCK7YbjLjxM1h4Hmr+XvmKHKhhDM4lSZy117vHEWOAALB7QPGFOkrglWXemFli1xPh09MrG6badv4WDsKEHZlN+Kkdu19yGxYQdRHa8Y/Tqkqlf1YfAi+Ggtvn0CgTECurbZxWK6tT1t7SNwZZ5seYvYCPb+2zUkrGAE="}]',
                },
                {
                    "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                    "call_id": "toolu_01Km7KWr758ZN6CTefDBozBs",
                    "name": "read_file",
                    "type": "function_call",
                    "id": "fc_toolu_01Km7KWr758ZN6CTefDBozBs",
                    "namespace": None,
                    "status": "completed",
                },
            ],
            "status": "completed",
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
                "output_tokens": 343,
                "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 166, "text_tokens": 177},
                "total_tokens": 1219,
                "cost": 0.005618000000000001,
                "speed": "standard",
            },
            "provider_specific_fields": {
                "citations": None,
                "thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "I'm going to read shop/validation.py first, since that's the file the user asked for and it's where line 18 sits. Before picking the next file, I want to think through how zero, negative, and non-integer quantities get handled. I'll keep the read to the start of the file through about line 60.\n\nStill unsure whether rejecting zero quantities is intended behavior or a bug, so I'll hold off on judging it until I've seen the code.\n\n",
                        "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                    },
                    {
                        "type": "thinking",
                        "thinking": 'Next I\'m checking shop/validation.py, where validate_quantity lives, to see how it handles zero, negatives, and non-integers like 1.5 or "2", including whether a type check runs before the numeric comparison.\n\n',
                        "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_1,
                    },
                ],
            },
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQSkAYKEAgkGAI4AUIIdGhpbmtpbmcSDJuB+67YgFILAYoP+BoMBTvitWE6fJkfhGCQIjBvZfG4O8W5dQIPW+J1v2LWja5htkW5ojLzoer4"
    "Zz6qKvmZnPYTroSoG0EcoNuxuowqrQVSpkLHmRhPTZs4gQScDafKTtlT5vlqJRvUTlg3zwKGfqkyXExNrRgUkwze1NUh18SzAVGm4Lsn8DG9"
    "RNfhtsYiuhktxSED1Nzrt63u7VPYJLCjqProOnmhi9uGGeqDTgc212tCEJPc6844zbtWjj8pplyqzqEh936DRAhLDhtdfidG7Lz2To4NwMK+"
    "VAa3VwyNUMDJtsOMMkiQ5SbO39yhQlkMKOXrLqT8htX/n3ZzqSiq11OJzZ8kll3eILgTkaI7i5V89sx4mBOpiZ3yy8Qvqt7N3kFjGfJc+QOF"
    "FHJlrgtaBFVCDInXQJcNAxdZ12NUE7HgLC7iiHEMErOGyUxzs6YF9Rz8IB7zBppdmUxG03rTqTW3bF7CnPcSmNGA41bhqYeTZZmpfKKEhgCt"
    "YwnbfJShLeqK4UEF1DyjXbVPdt2ZEZ6Re5vK/P9XAj94I5FVilh94FI4+pFXTHL51Myfcj3eqiebAyxqLNtAy9GA+J31QdonnX//liU1JVBp"
    "A8v82ox157Xqgaz1PnttJMp3Eg4tSfDFTAn3PCMsVjYZxs5zdKD04NMEQZmazF71fpsRCFEHV8IhzCznnGT/QVlYfilirhy3MQzreVy+TPIP"
    "r2Tt3B7aQ3HyswjHMORuPk1IP1R5TP4WuiGeozM+VejVrT3q3OQRWmPwYRKOPtg+aLY//Aacdnoni/w0IGBOzLVJva8WX41V5t5HeJABD/VT"
    "1HBatUfXspSaUdbBbrA9fB0GgWZvy7d0bujKNkUoSNKSgNY9r+7c/hcmBEsCQ0f/hk3oU3Ix9ISo5a2GbvrS/wMaZC4/MWwrVxggNSebd6jf"
    "O9huVh7wHQJA0EmqYhpwta/XC+/fq7JgiNTrFmlYJkLsD9sAi9svUqRrXb/pmrmxFFaHuJ29EWFFOz4FGAE="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQSwwcKEQgkGAI4AUIJbmFycmF0aW9uEgxW7kua2E0Sm99BjkcaDBF9Z+FCY887+Xbl+CIwUyw/ao2nVLYZTMQFJ6ofNXZKz/JmQggxg5ee"
    "RNzo2KE1cQLbI3tw3T++e5M24iUOKt8GV7RuHduj5kq27lQZK/GIRF+3YqLdFCApSaGeB6WRc1B8gHiW+//3pq7nFmh2rWZeuRiCWwzJv1/a"
    "xRh/HSBDkWU9Bd/yYVTab/ecZRp1u4+HTMwN3muE+4hXKz61q/Ry0AvLojEernTAijqM8RbyAWlXm25rXUxruDiPyKMIk0jQGhyFORdAIcyl"
    "FKNUAqsnIlU/NgdFGxZS4gVbBMOa3KCMZEIdIXbt2XUENQEM6BXylt5vibXB6Rr+we6871UhUVE4Jj1m5Wi2GTfFRusYd+/qhMJp2151AXrA"
    "VOSMSYhfPSzmzbMnGP1t1eS74LuO77Ttm390/sDgTWMGMG3GH8Dts3Z3slWpCdKOM5lPxbp7CHLBTXNM351turPu8yC+/r4sxyQmNgHTj9RX"
    "IRvofik8QUQxBu/WEFcvy3A03wCvrq2gbcIyJs97HQAhoUspDjeuLMmjguiCN2nH50swQRSTIFo00n79BcRyT8PiExlQLrZDBgAGYMXlZfDP"
    "upym+ui9JNNfW660+5APIcnHZHuPkqTefQpku658N3wampbBzG9JkRXSMDklju5NK0IRKiMlP9O6VeNYED5TEyUBRSswJLi5vBgq9WgUOeQS"
    "Cczq7LdPhlDJ6Mmpxl3hGu+NO//pxTuIZf8DgpB0qtYMtPvW8AJMzhvBfh9NKNEsJtevcwyfsNPBme/IfN+qppUKbhNc48TkX+GzjXL2RI5f"
    "frV41+CH/Ua5nV/W7o31TZBhtCXu5Whfru76WjtXHsU7NJ+0v2E17LFNdQS2S75Oy+NAMdHs3p9xhcIm7tQuZgSvIU+fRoqbHMt6TW7xx2U+"
    "USCGftUrHWclcKPRQ6tu9bRF609GKyXV9VolKge1hHG7k0Xgv2T70MLWf/iBcrPpztaxmPBWEe82z8W+mcB4zEMGG7HzNVSLJC1LmUPGXVtZ"
    "9VSPhXV/RilDRlLAWirk9qGvPZpygmCTP7EZd0OhAPuUhLVPiX4lM22eh5E8oUcFJcs8cN+JmaQCTg684DKbNc2LTxg3Y42g+Oaum31IQXA6"
    "psEbs4z7RiXFL4cQsTNxhYl9/U4ZzRnkhmVKE6S1/YgcICK34DSgsjGlTzA4XhHVfTbGw67vjeS1VkzM2UDIKfDzSVESE8/rhIkrAJEYAQ=="
)

CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "anthropic/claude-opus-5-6"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
        **{
            "model": "claude-opus-5-6",
            "id": "msg_011CiGxYLye8fuuwQozVHJbU",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'll figure out which file to explain next and then make the call. The user wants the validation file first, so I'll read it, starting at line 18 through line 60.\n\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'm reading `validate_quantity` in `shop/validation.py` (line 18) to see how it treats zero, negatives, floats, strings and booleans, then I'll compare that with the tests.\n\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01AThBPwiASk5sva95VsGFcA",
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
                "cache_creation_input_tokens": 872,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 216,
                "output_tokens_details": {"thinking_tokens": 37},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        **{
            "model": "anthropic/claude-opus-5-6",
            "output": [
                {
                    "type": "reasoning",
                    "id": ANY,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I'll figure out which file to explain next and then make the call. The user wants the validation file first, so I'll read it, starting at line 18 through line 60.\n\nI'm reading `validate_quantity` in `shop/validation.py` (line 18) to see how it treats zero, negatives, floats, strings and booleans, then I'll compare that with the tests.\n\n",
                            "annotations": [],
                        }
                    ],
                    "phase": None,
                    "encrypted_content": '[{"type":"thinking","thinking":"I\'ll figure out which file to explain next and then make the call. The user wants the validation file first, so I\'ll read it, starting at line 18 through line 60.\\n\\n","signature":"CAQSkAYKEAgkGAI4AUIIdGhpbmtpbmcSDJuB+67YgFILAYoP+BoMBTvitWE6fJkfhGCQIjBvZfG4O8W5dQIPW+J1v2LWja5htkW5ojLzoer4Zz6qKvmZnPYTroSoG0EcoNuxuowqrQVSpkLHmRhPTZs4gQScDafKTtlT5vlqJRvUTlg3zwKGfqkyXExNrRgUkwze1NUh18SzAVGm4Lsn8DG9RNfhtsYiuhktxSED1Nzrt63u7VPYJLCjqProOnmhi9uGGeqDTgc212tCEJPc6844zbtWjj8pplyqzqEh936DRAhLDhtdfidG7Lz2To4NwMK+VAa3VwyNUMDJtsOMMkiQ5SbO39yhQlkMKOXrLqT8htX/n3ZzqSiq11OJzZ8kll3eILgTkaI7i5V89sx4mBOpiZ3yy8Qvqt7N3kFjGfJc+QOFFHJlrgtaBFVCDInXQJcNAxdZ12NUE7HgLC7iiHEMErOGyUxzs6YF9Rz8IB7zBppdmUxG03rTqTW3bF7CnPcSmNGA41bhqYeTZZmpfKKEhgCtYwnbfJShLeqK4UEF1DyjXbVPdt2ZEZ6Re5vK/P9XAj94I5FVilh94FI4+pFXTHL51Myfcj3eqiebAyxqLNtAy9GA+J31QdonnX//liU1JVBpA8v82ox157Xqgaz1PnttJMp3Eg4tSfDFTAn3PCMsVjYZxs5zdKD04NMEQZmazF71fpsRCFEHV8IhzCznnGT/QVlYfilirhy3MQzreVy+TPIPr2Tt3B7aQ3HyswjHMORuPk1IP1R5TP4WuiGeozM+VejVrT3q3OQRWmPwYRKOPtg+aLY//Aacdnoni/w0IGBOzLVJva8WX41V5t5HeJABD/VT1HBatUfXspSaUdbBbrA9fB0GgWZvy7d0bujKNkUoSNKSgNY9r+7c/hcmBEsCQ0f/hk3oU3Ix9ISo5a2GbvrS/wMaZC4/MWwrVxggNSebd6jfO9huVh7wHQJA0EmqYhpwta/XC+/fq7JgiNTrFmlYJkLsD9sAi9svUqRrXb/pmrmxFFaHuJ29EWFFOz4FGAE="},{"type":"thinking","thinking":"I\'m reading `validate_quantity` in `shop/validation.py` (line 18) to see how it treats zero, negatives, floats, strings and booleans, then I\'ll compare that with the tests.\\n\\n","signature":"CAQSwwcKEQgkGAI4AUIJbmFycmF0aW9uEgxW7kua2E0Sm99BjkcaDBF9Z+FCY887+Xbl+CIwUyw/ao2nVLYZTMQFJ6ofNXZKz/JmQggxg5eeRNzo2KE1cQLbI3tw3T++e5M24iUOKt8GV7RuHduj5kq27lQZK/GIRF+3YqLdFCApSaGeB6WRc1B8gHiW+//3pq7nFmh2rWZeuRiCWwzJv1/axRh/HSBDkWU9Bd/yYVTab/ecZRp1u4+HTMwN3muE+4hXKz61q/Ry0AvLojEernTAijqM8RbyAWlXm25rXUxruDiPyKMIk0jQGhyFORdAIcylFKNUAqsnIlU/NgdFGxZS4gVbBMOa3KCMZEIdIXbt2XUENQEM6BXylt5vibXB6Rr+we6871UhUVE4Jj1m5Wi2GTfFRusYd+/qhMJp2151AXrAVOSMSYhfPSzmzbMnGP1t1eS74LuO77Ttm390/sDgTWMGMG3GH8Dts3Z3slWpCdKOM5lPxbp7CHLBTXNM351turPu8yC+/r4sxyQmNgHTj9RXIRvofik8QUQxBu/WEFcvy3A03wCvrq2gbcIyJs97HQAhoUspDjeuLMmjguiCN2nH50swQRSTIFo00n79BcRyT8PiExlQLrZDBgAGYMXlZfDPupym+ui9JNNfW660+5APIcnHZHuPkqTefQpku658N3wampbBzG9JkRXSMDklju5NK0IRKiMlP9O6VeNYED5TEyUBRSswJLi5vBgq9WgUOeQSCczq7LdPhlDJ6Mmpxl3hGu+NO//pxTuIZf8DgpB0qtYMtPvW8AJMzhvBfh9NKNEsJtevcwyfsNPBme/IfN+qppUKbhNc48TkX+GzjXL2RI5ffrV41+CH/Ua5nV/W7o31TZBhtCXu5Whfru76WjtXHsU7NJ+0v2E17LFNdQS2S75Oy+NAMdHs3p9xhcIm7tQuZgSvIU+fRoqbHMt6TW7xx2U+USCGftUrHWclcKPRQ6tu9bRF609GKyXV9VolKge1hHG7k0Xgv2T70MLWf/iBcrPpztaxmPBWEe82z8W+mcB4zEMGG7HzNVSLJC1LmUPGXVtZ9VSPhXV/RilDRlLAWirk9qGvPZpygmCTP7EZd0OhAPuUhLVPiX4lM22eh5E8oUcFJcs8cN+JmaQCTg684DKbNc2LTxg3Y42g+Oaum31IQXA6psEbs4z7RiXFL4cQsTNxhYl9/U4ZzRnkhmVKE6S1/YgcICK34DSgsjGlTzA4XhHVfTbGw67vjeS1VkzM2UDIKfDzSVESE8/rhIkrAJEYAQ=="}]',
                },
                {
                    "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                    "call_id": "toolu_01AThBPwiASk5sva95VsGFcA",
                    "name": "read_file",
                    "type": "function_call",
                    "id": "fc_toolu_01AThBPwiASk5sva95VsGFcA",
                    "namespace": None,
                    "status": "completed",
                },
            ],
            "status": "completed",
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
                "output_tokens": 216,
                "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 37, "text_tokens": 179},
                "total_tokens": 1092,
                "cost": 0.008696,
                "speed": "standard",
            },
            "provider_specific_fields": {
                "citations": None,
                "thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "I'll figure out which file to explain next and then make the call. The user wants the validation file first, so I'll read it, starting at line 18 through line 60.\n\n",
                        "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                    },
                    {
                        "type": "thinking",
                        "thinking": "I'm reading `validate_quantity` in `shop/validation.py` (line 18) to see how it treats zero, negatives, floats, strings and booleans, then I'll compare that with the tests.\n\n",
                        "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                    },
                ],
            },
        },
    },
)
