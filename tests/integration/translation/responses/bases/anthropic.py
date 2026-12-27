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
    "CAQSswcKEAgkGAI4AUIIdGhpbmtpbmcSDF/QmDU0VULV9T7+pxoMRHV14LxQgW85b1n5IjAeGJyUoVEUdCXuE6qm5uEul5VXz0IhmJ/e8Kch"
    "enjAWVw4yvESUZVpHNcsQTFH3q4q0AanpTfJjKDicpfA97Z2Tccfp58QJRNGGQEmZHdSTdmUH77stvybrpuUApSQ7b0frHz5IDd0ZnotvJxf"
    "0NmSncyiJzYRVraOAtkqusJi9JXr/ANCKvSnlgWjWfckN+rdQn4kGMx6iG1vONu05z/OGNBU76P5WM+sMEybV34ciErbHIXZYc8xBYvKQhBE"
    "qUQrPgyl+k1O3t1rxXgaY/imO6qaxOqLiGZi2QagVIC8xViXw9N4rgAI5CS+62hvRKB1NA07Lt+k4NhisuvVoMFC0iqYgYfYgTAyrFb6ntKR"
    "lfwW312rtMGMomFf8gOu67Wqul1l2MBua+fNDtCiFr68oH2OL8fsjKpoP87maUfx2jH1IKrXLJ4Zox56n1x6XDfcoyq4SZc6Rng7dhJ2HkXz"
    "k8THrvkUYP1OvzqR57sI05qDS8XX7yEWGZduWN5Ug7I0dvimYqRmnZ4fQvtQKzMYcabCsgPFjOnIyYjahx5i17B7UkWxo7DeSbBUHWUhYarP"
    "fsczjEpZ3PVWSwMWDKUdAIjSQW9jj5xicslnVL3WM4pkkAf4/bFIz04qFl7kQYvi/SCi8QePu41kydKxvH3QVdaoTnMGyTAddc+g4QThHe0B"
    "4nfRuEDb2tx2apJCjN7QqnppCaSET9mosBm2+ydGWFrcQ2qfjwHf8sgjgjJV9k0nTY6zq3e4t7RijSENifCF7yQPoNZsiiIRVYTQ0rLDMAi1"
    "toaT7Hn3iZkpCxcbPGxCCyoOVDSmnUNvcJdOjsAMgBYjVdIHeScAIajxapIa0rEMyyUIBgbEu9UqugfuGEgJpJwedyPvU8tkSssdAddrmXlM"
    "gKwbbg/LD5o58WnyzveZ8zBglDqKshC/1uu8mp6RbvI98j7zeDyqG525pdPhQOVDCs9glTnTZOFl5sqwiYmQ/HX7GbDexYCIhyIb4zppKIKQ"
    "pvIyUT+rkUf6rwv02mVA2GaRooSZuHITJn3QFuYmk2qrrPgQ3c4aK3ObVMZpqLvi4r3mf3SxDOL7JxMKq86yMtpBPgPDLf54+Ufante0tKqF"
    "lS/h90o/51cGl9peuNDY/Ak2jMROc3V30g/wspEjlHExks/5ncIpX88SlElnWHO+lerUR/B0Mz9PhWbNhRgB"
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
        "model": "claude-sonnet-5-6",
        "id": "msg_011CiSSq3UCn466rehjkb36j",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'm going to read the validation file first, so I'll explain which file I'm opening and then make the call. I'm weighing whether to read the test file alongside it, but the user asked for validation first, so I'll keep to that. I'm checking how it handles zero, negative, and non-integer inputs before I decide what to open next. Line 18 looks like the relevant spot, so I'll read roughly lines 1 to 60.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py` first, since it defines `validate_quantity` and should show how zero, negative and non-integer quantities are each handled.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01QHoeBArAU4rAfvVYqMvZ46",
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
            "output_tokens": 234,
            "output_tokens_details": {"thinking_tokens": 85},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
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
                        "text": "I'm going to read the validation file first, so I'll explain which file I'm opening and then make the call. I'm weighing whether to read the test file alongside it, but the user asked for validation first, so I'll keep to that. I'm checking how it handles zero, negative, and non-integer inputs before I decide what to open next. Line 18 looks like the relevant spot, so I'll read roughly lines 1 to 60.\n\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": '[{"type":"thinking","thinking":"I\'m going to read the validation file first, so I\'ll explain which file I\'m opening and then make the call. I\'m weighing whether to read the test file alongside it, but the user asked for validation first, so I\'ll keep to that. I\'m checking how it handles zero, negative, and non-integer inputs before I decide what to open next. Line 18 looks like the relevant spot, so I\'ll read roughly lines 1 to 60.\\n\\n","signature":"CAQSswcKEAgkGAI4AUIIdGhpbmtpbmcSDF/QmDU0VULV9T7+pxoMRHV14LxQgW85b1n5IjAeGJyUoVEUdCXuE6qm5uEul5VXz0IhmJ/e8KchenjAWVw4yvESUZVpHNcsQTFH3q4q0AanpTfJjKDicpfA97Z2Tccfp58QJRNGGQEmZHdSTdmUH77stvybrpuUApSQ7b0frHz5IDd0ZnotvJxf0NmSncyiJzYRVraOAtkqusJi9JXr/ANCKvSnlgWjWfckN+rdQn4kGMx6iG1vONu05z/OGNBU76P5WM+sMEybV34ciErbHIXZYc8xBYvKQhBEqUQrPgyl+k1O3t1rxXgaY/imO6qaxOqLiGZi2QagVIC8xViXw9N4rgAI5CS+62hvRKB1NA07Lt+k4NhisuvVoMFC0iqYgYfYgTAyrFb6ntKRlfwW312rtMGMomFf8gOu67Wqul1l2MBua+fNDtCiFr68oH2OL8fsjKpoP87maUfx2jH1IKrXLJ4Zox56n1x6XDfcoyq4SZc6Rng7dhJ2HkXzk8THrvkUYP1OvzqR57sI05qDS8XX7yEWGZduWN5Ug7I0dvimYqRmnZ4fQvtQKzMYcabCsgPFjOnIyYjahx5i17B7UkWxo7DeSbBUHWUhYarPfsczjEpZ3PVWSwMWDKUdAIjSQW9jj5xicslnVL3WM4pkkAf4/bFIz04qFl7kQYvi/SCi8QePu41kydKxvH3QVdaoTnMGyTAddc+g4QThHe0B4nfRuEDb2tx2apJCjN7QqnppCaSET9mosBm2+ydGWFrcQ2qfjwHf8sgjgjJV9k0nTY6zq3e4t7RijSENifCF7yQPoNZsiiIRVYTQ0rLDMAi1toaT7Hn3iZkpCxcbPGxCCyoOVDSmnUNvcJdOjsAMgBYjVdIHeScAIajxapIa0rEMyyUIBgbEu9UqugfuGEgJpJwedyPvU8tkSssdAddrmXlMgKwbbg/LD5o58WnyzveZ8zBglDqKshC/1uu8mp6RbvI98j7zeDyqG525pdPhQOVDCs9glTnTZOFl5sqwiYmQ/HX7GbDexYCIhyIb4zppKIKQpvIyUT+rkUf6rwv02mVA2GaRooSZuHITJn3QFuYmk2qrrPgQ3c4aK3ObVMZpqLvi4r3mf3SxDOL7JxMKq86yMtpBPgPDLf54+Ufante0tKqFlS/h90o/51cGl9peuNDY/Ak2jMROc3V30g/wspEjlHExks/5ncIpX88SlElnWHO+lerUR/B0Mz9PhWbNhRgB"}]',
            },
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll read `shop/validation.py` first, since it defines `validate_quantity` and should show how zero, negative and non-integer quantities are each handled.",
                        "annotations": [],
                    }
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01QHoeBArAU4rAfvVYqMvZ46",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01QHoeBArAU4rAfvVYqMvZ46",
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
            "output_tokens": 234,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 85, "text_tokens": 149},
            "total_tokens": 1110,
            "cost": 0.004528000000000001,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I'm going to read the validation file first, so I'll explain which file I'm opening and then make the call. I'm weighing whether to read the test file alongside it, but the user asked for validation first, so I'll keep to that. I'm checking how it handles zero, negative, and non-integer inputs before I decide what to open next. Line 18 looks like the relevant spot, so I'll read roughly lines 1 to 60.\n\n",
                    "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
                }
            ],
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS1gYKEAgkGAI4AUIIdGhpbmtpbmcSDPc8VPxpmVDsle1G3BoM5a+Y8SgbsOf1XsC2IjDCU7HcB52fobovjYdEwFuzQGp2oHWKi42K+43e"
    "MuL+JtT9KGnchJfvT1BbGhEghT0q8wUAizK8iMjZ0jSAVvFK6Y7Dri7nVNG7bUFDNVDAuOO8tY0kfIB1bcfA8O7WiiU7gY+m1p79GCXsdhAo"
    "nwmN5mRwjckhNAItrYjmR+BcAOGWcoH8f4EwdB0vv8VT+vFuTP9810IqVJZTYHEbMuNeqfaE/SdJhOR1cgfJPrAiEYSrGoH5QhgsiGCwu0TL"
    "1kMJcB541v2hIwgLRST5n2BtxmPDqXBAlfoBZBMHWhG91Ct5/DzH6klyYzXFNZ4BwMz3MuyaPZP55uA80iWhCoPwVkAszofeIoJz6hvz9oru"
    "YzdFof4EdVYDoxMqz6DFUOmAn9Neu4U8GKcJdozkuejYMN25pmGx/gq/CkrsWy7xtPNShxIGh0tq3Q5lvyjRzGc1w4Xv2IqYYZZbQMk4UDH4"
    "Ox6gZHQLBq6gX4gPJNvW6V2ACgqMWyZn9WNlV1qMSdJw7GD4WCpG5WSy3FE1nFO6FJMgfTcTOqg3u2oS+Q7BvzwSa5202d1g4GijlznREOvQ"
    "o3TmIgaKl0QlspWX52QWrw/QoSobn2NQrbcliS+9HnMEyhZJPCwuuXHHcEKVuNlithqJljYKyqTaUcL8UK3nn7vHBcD/t3Lyoh6zXnTajuih"
    "qePJcmBAG1vubBte6Ga6vPXQUR1/rQAEMPnZoWb191tvZrcWdcznLqn7uoR+59ppzAv9MVsh0rh9y0u3eqTsllEgoluweA4A6RAeCoGqWmZk"
    "nWgtIFrM9uIh/JW6Aj9+rhy3PsuUStq58K3MU8oisTW0l2uP7tWI16HjsYD+ewr56x9kqgFRtyVxHpdUUVugswL8yQq8JqmREH7wqdiKRYk7"
    "TBerG8X20iRHsMy02bYcpjAPo5rJ1TS0yMy606vQ5ERMPS8zTRxjn1YR33eyDNVa0Mo6jiCZFgwmT2fq86+Do0dGsGD5GHSNJjltSXx074KR"
    "1+mCRrtM9g/ugldm5wDtKIR8KzzBvyjqh/jhtoWbWKYcWj/Hpuu37iD8CFA7t3OxdhgB"
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQS5wcKEQgkGAI4AUIJbmFycmF0aW9uEgwdXAq/plHj0FR0duoaDMUimTAzktSYLI6/niIwgD20AdZenFzJQG7SgEy0WXaTFqRfm65fTMAv"
    "7//LrryitY6uikxYQugKLVARLh1lKoMHdabnviuEgcaPpRNAxtfPju/+4i62Np99BnqcplEumdBvorYTG83KWQCy+0F8MzIKhqNwURGSe3y7"
    "TI3VeBHlzPLCFi5YUTR8ygTArXxxtYbbqE4dweccCoXLIYE1yyMCnPJi70LL/VD1A7fh2O2umMr7QC88AXrx3+kE9SJIFPRjS4wQgnRtLFnm"
    "WY7TY1Z7OmLmNPIABuE5r22Puc8L5eQJVWCndqrwR8/2/ft8SZCDBAyElsQaXM0rLdiEQ82brXGmVvGMYJFFt7wiKxKGwuV+r6HH68WdLgxd"
    "D6+jFcmHsaOvs1kUfoeuOIT0GUausocSjfwnt6tD/fLtSrasAY2QhYa70twY29h9vL/TXbA85bXIqRYFaGmi3vhmN5o8j61f39ZqcFoYdpw7"
    "7VC3IJgLn0/cN9VSENzR1AvhLNLf3IodPfgz1hnt0Lr5Es6HnX5yW3X/XG7/EyDSxeu6Bqbo7AgW348JI5j/4MydAcPhrl0Vd0/ehHaHtrbg"
    "uX5bfTmfFP9bf45vyuhhIQ/FAgf324JDxSnH85793NKQESXpv6IRNPupb91WNliCbPkk6bubLlDDYDGFGENHe0g8Ayj/Ou3+QGHKu15DVhJV"
    "DZ15az6VP8rdLVWS1/DKsqKW+48VpexIwjDurh6DyLPhaItV7aRaL2yBZKnPYyhBI290yPdpKPshlG6nac4j8nvFUiiD4P3gA+qoTzrl10iZ"
    "Ujfr1/nboMKcFbq9znb+XGPl3Cov0WHGqDu73G2vS5/XrBGsi2Lfc45rkg+y4rg4Rmr4zfAgBDjLCtit5eL5pHoHzEHkCoIyJG9IyuMKt+dE"
    "0EBCO2CPvrk+WdwhsFCDwWHGKFsg3e1LnwNxczCTUgEpuRjzRLyE0O8Cbl0vAQuUS01s1LL/NdPKI/ZHu6ANCBfEErZKY9UOuglWeTFJBTx+"
    "Y4S+l1GX6xFeEYZ2dEhH+uud+7+xM/z48gah1IzDlNHK+zyxoEbeX4Zv3CayGHbt74u6Mi4LjsGZTUf7jhXef5Eskr48KIOnvzoQ1NrFXqVM"
    "l/Dl3nIKPyoe/e09E3p8SUJAoncpGSAlxYiUmsJx+wgepfc+RMKnSZPAPsYaabNg7GMJXnkX0sR/f7oTKegiLBUH1M8OvKUrkILlH2bgEUp/"
    "oqdC9vWW43CNC6CgCwVsG/nODXbFd5LTncv5z9dShFYYAQ=="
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
        "model": "claude-opus-5-6",
        "id": "msg_011CiSSppY5XN79aoGRtktYy",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll read the validation file first, since the user asked for that one before the test file. I'll do that single read now and tell the user which file comes next before making the tool call.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading shop/validation.py from the top, since validate_quantity at line 18 depends on its imports and constants, and I'll check how it treats zero, negatives, and non-integers like 1.5, \"2\", or True.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01Kgfq6Rapb7UgPcJk3H4XCd",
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
            "output_tokens": 240,
            "output_tokens_details": {"thinking_tokens": 49},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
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
                        "text": "I'll read the validation file first, since the user asked for that one before the test file. I'll do that single read now and tell the user which file comes next before making the tool call.\n\nI'm reading shop/validation.py from the top, since validate_quantity at line 18 depends on its imports and constants, and I'll check how it treats zero, negatives, and non-integers like 1.5, \"2\", or True.\n\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": '[{"type":"thinking","thinking":"I\'ll read the validation file first, since the user asked for that one before the test file. I\'ll do that single read now and tell the user which file comes next before making the tool call.\\n\\n","signature":"CAQS1gYKEAgkGAI4AUIIdGhpbmtpbmcSDPc8VPxpmVDsle1G3BoM5a+Y8SgbsOf1XsC2IjDCU7HcB52fobovjYdEwFuzQGp2oHWKi42K+43eMuL+JtT9KGnchJfvT1BbGhEghT0q8wUAizK8iMjZ0jSAVvFK6Y7Dri7nVNG7bUFDNVDAuOO8tY0kfIB1bcfA8O7WiiU7gY+m1p79GCXsdhAonwmN5mRwjckhNAItrYjmR+BcAOGWcoH8f4EwdB0vv8VT+vFuTP9810IqVJZTYHEbMuNeqfaE/SdJhOR1cgfJPrAiEYSrGoH5QhgsiGCwu0TL1kMJcB541v2hIwgLRST5n2BtxmPDqXBAlfoBZBMHWhG91Ct5/DzH6klyYzXFNZ4BwMz3MuyaPZP55uA80iWhCoPwVkAszofeIoJz6hvz9oruYzdFof4EdVYDoxMqz6DFUOmAn9Neu4U8GKcJdozkuejYMN25pmGx/gq/CkrsWy7xtPNShxIGh0tq3Q5lvyjRzGc1w4Xv2IqYYZZbQMk4UDH4Ox6gZHQLBq6gX4gPJNvW6V2ACgqMWyZn9WNlV1qMSdJw7GD4WCpG5WSy3FE1nFO6FJMgfTcTOqg3u2oS+Q7BvzwSa5202d1g4GijlznREOvQo3TmIgaKl0QlspWX52QWrw/QoSobn2NQrbcliS+9HnMEyhZJPCwuuXHHcEKVuNlithqJljYKyqTaUcL8UK3nn7vHBcD/t3Lyoh6zXnTajuihqePJcmBAG1vubBte6Ga6vPXQUR1/rQAEMPnZoWb191tvZrcWdcznLqn7uoR+59ppzAv9MVsh0rh9y0u3eqTsllEgoluweA4A6RAeCoGqWmZknWgtIFrM9uIh/JW6Aj9+rhy3PsuUStq58K3MU8oisTW0l2uP7tWI16HjsYD+ewr56x9kqgFRtyVxHpdUUVugswL8yQq8JqmREH7wqdiKRYk7TBerG8X20iRHsMy02bYcpjAPo5rJ1TS0yMy606vQ5ERMPS8zTRxjn1YR33eyDNVa0Mo6jiCZFgwmT2fq86+Do0dGsGD5GHSNJjltSXx074KR1+mCRrtM9g/ugldm5wDtKIR8KzzBvyjqh/jhtoWbWKYcWj/Hpuu37iD8CFA7t3OxdhgB"},{"type":"thinking","thinking":"I\'m reading shop/validation.py from the top, since validate_quantity at line 18 depends on its imports and constants, and I\'ll check how it treats zero, negatives, and non-integers like 1.5, \\"2\\", or True.\\n\\n","signature":"CAQS5wcKEQgkGAI4AUIJbmFycmF0aW9uEgwdXAq/plHj0FR0duoaDMUimTAzktSYLI6/niIwgD20AdZenFzJQG7SgEy0WXaTFqRfm65fTMAv7//LrryitY6uikxYQugKLVARLh1lKoMHdabnviuEgcaPpRNAxtfPju/+4i62Np99BnqcplEumdBvorYTG83KWQCy+0F8MzIKhqNwURGSe3y7TI3VeBHlzPLCFi5YUTR8ygTArXxxtYbbqE4dweccCoXLIYE1yyMCnPJi70LL/VD1A7fh2O2umMr7QC88AXrx3+kE9SJIFPRjS4wQgnRtLFnmWY7TY1Z7OmLmNPIABuE5r22Puc8L5eQJVWCndqrwR8/2/ft8SZCDBAyElsQaXM0rLdiEQ82brXGmVvGMYJFFt7wiKxKGwuV+r6HH68WdLgxdD6+jFcmHsaOvs1kUfoeuOIT0GUausocSjfwnt6tD/fLtSrasAY2QhYa70twY29h9vL/TXbA85bXIqRYFaGmi3vhmN5o8j61f39ZqcFoYdpw77VC3IJgLn0/cN9VSENzR1AvhLNLf3IodPfgz1hnt0Lr5Es6HnX5yW3X/XG7/EyDSxeu6Bqbo7AgW348JI5j/4MydAcPhrl0Vd0/ehHaHtrbguX5bfTmfFP9bf45vyuhhIQ/FAgf324JDxSnH85793NKQESXpv6IRNPupb91WNliCbPkk6bubLlDDYDGFGENHe0g8Ayj/Ou3+QGHKu15DVhJVDZ15az6VP8rdLVWS1/DKsqKW+48VpexIwjDurh6DyLPhaItV7aRaL2yBZKnPYyhBI290yPdpKPshlG6nac4j8nvFUiiD4P3gA+qoTzrl10iZUjfr1/nboMKcFbq9znb+XGPl3Cov0WHGqDu73G2vS5/XrBGsi2Lfc45rkg+y4rg4Rmr4zfAgBDjLCtit5eL5pHoHzEHkCoIyJG9IyuMKt+dE0EBCO2CPvrk+WdwhsFCDwWHGKFsg3e1LnwNxczCTUgEpuRjzRLyE0O8Cbl0vAQuUS01s1LL/NdPKI/ZHu6ANCBfEErZKY9UOuglWeTFJBTx+Y4S+l1GX6xFeEYZ2dEhH+uud+7+xM/z48gah1IzDlNHK+zyxoEbeX4Zv3CayGHbt74u6Mi4LjsGZTUf7jhXef5Eskr48KIOnvzoQ1NrFXqVMl/Dl3nIKPyoe/e09E3p8SUJAoncpGSAlxYiUmsJx+wgepfc+RMKnSZPAPsYaabNg7GMJXnkX0sR/f7oTKegiLBUH1M8OvKUrkILlH2bgEUp/oqdC9vWW43CNC6CgCwVsG/nODXbFd5LTncv5z9dShFYYAQ=="}]',
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01Kgfq6Rapb7UgPcJk3H4XCd",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01Kgfq6Rapb7UgPcJk3H4XCd",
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
            "output_tokens": 240,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 49, "text_tokens": 191},
            "total_tokens": 1116,
            "cost": 0.009176,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I'll read the validation file first, since the user asked for that one before the test file. I'll do that single read now and tell the user which file comes next before making the tool call.\n\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'm reading shop/validation.py from the top, since validate_quantity at line 18 depends on its imports and constants, and I'll check how it treats zero, negatives, and non-integers like 1.5, \"2\", or True.\n\n",
                    "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
                },
            ],
        },
    },
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0: Final = (
    "CAQS0wcKEAgkGAI4AUIIdGhpbmtpbmcSDLFLHJ3kuGYlrwXd9xoM3tqy44gxpdsX3G2xIjCEhPLpd6qCvIY6RXnNuR58+DrN0vxr0+B1lRv1"
    "emYgwbHvWaMTafBuMgrPJmwBXVcq8AaOKG1I6tBFabEvB2LMZHyXt+pSiHTHOb7ZBU2V2XxTMk8yJOy69wETWUViT4RvWMVMOVPsjCmiX7N3"
    "dEbrWpxYWKZfkU+h0nGLB7pd53z+ONlt10sEW3869UbtQ6SYAFdtBZWmBkK2C6Hi0KTNSkj2Pkk4ebZbjBur39ho4xPPXcbseA27xLE4enCZ"
    "D4+x+ElIuASEJR69bT9OnTD7EPA7wH8bjZED9Q49WPh6M6lNIlGjEEMaczrYlWIgZGg5Mm5DzH647xVCZ/IhQ/6rfct0IZYh9/j4rCyFnOpQ"
    "DKvp8wZtZGwfYGO6YP/FMe5tT3Zc2mpXsjwIXmQk0wMb9Sv2f6KDCQtrHbigpOouAyc+7YRiB6m1s8ysRhZbAG0/otYlkF38aYrdUucNP/iX"
    "85JwJyAqUSB77uBgIJJy5KerQjQB5Vl9tFvTBf93kNr9WkQuhDVL3+PswsAWiFV1OjXLaZi24/FnRM9mOJCFleY5/Ez4g4Gas8UNBrVICQ4a"
    "IdOzRmW5ErwSZ0+jomjsTIf89hi7T9fQ7/WObqeW/RdePbU8CvBraUv+qEm+6TFmrLRswcHN4pAOu95gF6Rr43bi7eXdXroal/tNQq29Fjmj"
    "GvR6cxdJ3jBnDHUb+Xs4S5ij4vmT6552VI1UadNst8QkSJt+uma6HGqSN/BEgW4hf/D5DPXf83/MZuWQYK3fTQgFJgEnE9EFdqI3e050fksD"
    "fmwP/LPnXQypmb1gWE2Ffvq0urD2AIyzVL14Xm7qnyDa9dlvPqA2r61cseUcjXqB41j/q82u+3qX8v/Ggnuk5rJ7Tr3GjDkU4e+LRMROCW+9"
    "Nes1mQ3LenZXvdI72q/+ZrEbVvXLQks9aOTHMI+X7rSvF48P0D6rEncVipiFfKDqsaIFTUjbYb4Hnf9YXRE4rk1LHa4ZoVLWGFuYcov4sW7I"
    "Bk/OXlXSJd6y3W1Aaqk5zSrlX3UIuDO6U/e8SS/DBaFUrXP4/VSbb+XY/4bouXsmSCLOwQkiR+TNdi8cSd1+gN66e0/ckTqAcnO56qMquuwu"
    "3QYIQicweIlJP+Y630Zi2SYaEyLoQlSF0h6nLcZpPNRX2mpgEX8UVqpuXiigZLB7DXDDTdYmwbKybbA1dSxP71aKIomVymxtFF3SX0LZwZdA"
    "kikxch6MWjnBbWPfGAE="
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1: Final = (
    "CAQS2AcKEQgkGAI4AUIJbmFycmF0aW9uEgzdfhjc694JWgGVXoIaDGEEcoJfRQ7cd+70JSIwbdmfiBo7ocjU9t1HmKQh43fJ6jyhbycoT087"
    "Qlstou7Pu2E591RKmZOId0RKVFodKvQG2MpinY6k7OIrGODqaCMhQes3IfZP8BXsKr1/UPqU2EBePSNCSZ2NV+wjGfKghMEcvyW+dii6J3No"
    "ricGGYbF14GMY6AtkASgxaDhWSBABxuUFX+74TDPOO3TlbGRlaq2CyuqH+LdtLyUPrIX7P+MkaZgRUD+2vXZU1MEhMBsr2/G7WywimlAIpWT"
    "/ZHPMAZgvFLnHl8VbEF202xklL9NBT32o7rsrkoFeIQf0s78bUkl8Z+yo38kLwHqKmC6NGEsWSKZaPUDUYvl8Ee+6csaMZLBsKGtBAawGZ33"
    "gu65rmb5uw3O/7nZ/hFGXek331o627dB6O1IfzBNRVWiA8JsMdVSSvWvx+Zgjcq81rVLj3mIY2bAV+7NZesZzcLTZiCPMCEan3UcLcdOl2bu"
    "fcG4DuNHCRIoJUlen+sXc4jyFbrZI0rGUEHUh2+WXd+AP3DcrTAkGlwYJIC5iqIypTFIr/nS2gng6FkwWNLwd5ItvnaqbAKTJqfLo6Dcnc+h"
    "toYy/GLD2DU5A74ShjhdB/688CX33sPaXn1ur7Yy40z6mBKWVM8y/m7qF3BdzfRKvUnf5VmGdkekfmI+hnlOpoFxXJPoqItFIACeRigl/YjZ"
    "dc9eYtqt6heLFTYHZNnF8vCKgE5uC67d1rJSL2Ej4Cuqvg4nQyRoCV/pUMfqu2H8wY6Ws3xE7tr/H8an8HZG8K/lcTYesG3x3AJnIBIPszX1"
    "1LdD+jesfF3i6eVlvhxJx7tjAf+QEpBvwz2ii3SygE5iNps8Te5vAAPPznyZSY2V5FxCDIYq5GhRBuLGv8WJ6rXNuFKOh1otZrqanAknsMGY"
    "j36yT9si/DQsa3WoBTpLcsZHJ1DD8SePA0FqbVzG6eJgZW0bwbAMpIBG+6dCjnFuBeC+VAAaMeYH00KEKAnooN7Qd5VlxmEmkcP4Qv7Es8kg"
    "cB7ThFblrYiOShXCn6p1bwbqgVMklxejMyH2ShTOmEpGxg2yBNY7XMpz8WDB1e16pj/SV1Lc7HI2IMviMyOGL+1jUPVw+pMSfQcwE+G2HOfl"
    "UdjFo2T+kdtzAuwvDWMAhtf6jhC9XJHWnvD6gUBpW2/BsfOFx5yyMGIqe89Npyn2TELz9yTgUmu2ABhCBMj4ljmNfTzzFw43WpTowUkrkdtt"
    "Z3vosN5yu8HMXGIOE1cVJ50YAQ=="
)


CLAUDE_FABLE_5_2_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "anthropic/claude-fable-5-2"},
    expected_provider_endpoint="/v1/messages",
    expected_provider_headers={
        "x-api-key": "synthetic-anthropic-key",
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
        "id": "msg_011CiSSpcZzqezp49XYBQQKW",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll read the validation file first, starting with the function around line 18 and the lines just before it. I'm leaving the tests for now since the user asked for the validation file alone.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm opening shop/validation.py to check the imports, constants and helpers that affect how validate_quantity handles zero, negative and non-integer values.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01QZvNw7MYk93WX7Hr2DHYnA",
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
            "output_tokens": 275,
            "output_tokens_details": {"thinking_tokens": 96},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **RESPONSES_RESPONSE,
        "model": "anthropic/claude-fable-5-2",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll read the validation file first, starting with the function around line 18 and the lines just before it. I'm leaving the tests for now since the user asked for the validation file alone.\n\nI'm opening shop/validation.py to check the imports, constants and helpers that affect how validate_quantity handles zero, negative and non-integer values.\n\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": '[{"type":"thinking","thinking":"I\'ll read the validation file first, starting with the function around line 18 and the lines just before it. I\'m leaving the tests for now since the user asked for the validation file alone.\\n\\n","signature":"CAQS0wcKEAgkGAI4AUIIdGhpbmtpbmcSDLFLHJ3kuGYlrwXd9xoM3tqy44gxpdsX3G2xIjCEhPLpd6qCvIY6RXnNuR58+DrN0vxr0+B1lRv1emYgwbHvWaMTafBuMgrPJmwBXVcq8AaOKG1I6tBFabEvB2LMZHyXt+pSiHTHOb7ZBU2V2XxTMk8yJOy69wETWUViT4RvWMVMOVPsjCmiX7N3dEbrWpxYWKZfkU+h0nGLB7pd53z+ONlt10sEW3869UbtQ6SYAFdtBZWmBkK2C6Hi0KTNSkj2Pkk4ebZbjBur39ho4xPPXcbseA27xLE4enCZD4+x+ElIuASEJR69bT9OnTD7EPA7wH8bjZED9Q49WPh6M6lNIlGjEEMaczrYlWIgZGg5Mm5DzH647xVCZ/IhQ/6rfct0IZYh9/j4rCyFnOpQDKvp8wZtZGwfYGO6YP/FMe5tT3Zc2mpXsjwIXmQk0wMb9Sv2f6KDCQtrHbigpOouAyc+7YRiB6m1s8ysRhZbAG0/otYlkF38aYrdUucNP/iX85JwJyAqUSB77uBgIJJy5KerQjQB5Vl9tFvTBf93kNr9WkQuhDVL3+PswsAWiFV1OjXLaZi24/FnRM9mOJCFleY5/Ez4g4Gas8UNBrVICQ4aIdOzRmW5ErwSZ0+jomjsTIf89hi7T9fQ7/WObqeW/RdePbU8CvBraUv+qEm+6TFmrLRswcHN4pAOu95gF6Rr43bi7eXdXroal/tNQq29FjmjGvR6cxdJ3jBnDHUb+Xs4S5ij4vmT6552VI1UadNst8QkSJt+uma6HGqSN/BEgW4hf/D5DPXf83/MZuWQYK3fTQgFJgEnE9EFdqI3e050fksDfmwP/LPnXQypmb1gWE2Ffvq0urD2AIyzVL14Xm7qnyDa9dlvPqA2r61cseUcjXqB41j/q82u+3qX8v/Ggnuk5rJ7Tr3GjDkU4e+LRMROCW+9Nes1mQ3LenZXvdI72q/+ZrEbVvXLQks9aOTHMI+X7rSvF48P0D6rEncVipiFfKDqsaIFTUjbYb4Hnf9YXRE4rk1LHa4ZoVLWGFuYcov4sW7IBk/OXlXSJd6y3W1Aaqk5zSrlX3UIuDO6U/e8SS/DBaFUrXP4/VSbb+XY/4bouXsmSCLOwQkiR+TNdi8cSd1+gN66e0/ckTqAcnO56qMquuwu3QYIQicweIlJP+Y630Zi2SYaEyLoQlSF0h6nLcZpPNRX2mpgEX8UVqpuXiigZLB7DXDDTdYmwbKybbA1dSxP71aKIomVymxtFF3SX0LZwZdAkikxch6MWjnBbWPfGAE="},{"type":"thinking","thinking":"I\'m opening shop/validation.py to check the imports, constants and helpers that affect how validate_quantity handles zero, negative and non-integer values.\\n\\n","signature":"CAQS2AcKEQgkGAI4AUIJbmFycmF0aW9uEgzdfhjc694JWgGVXoIaDGEEcoJfRQ7cd+70JSIwbdmfiBo7ocjU9t1HmKQh43fJ6jyhbycoT087Qlstou7Pu2E591RKmZOId0RKVFodKvQG2MpinY6k7OIrGODqaCMhQes3IfZP8BXsKr1/UPqU2EBePSNCSZ2NV+wjGfKghMEcvyW+dii6J3NoricGGYbF14GMY6AtkASgxaDhWSBABxuUFX+74TDPOO3TlbGRlaq2CyuqH+LdtLyUPrIX7P+MkaZgRUD+2vXZU1MEhMBsr2/G7WywimlAIpWT/ZHPMAZgvFLnHl8VbEF202xklL9NBT32o7rsrkoFeIQf0s78bUkl8Z+yo38kLwHqKmC6NGEsWSKZaPUDUYvl8Ee+6csaMZLBsKGtBAawGZ33gu65rmb5uw3O/7nZ/hFGXek331o627dB6O1IfzBNRVWiA8JsMdVSSvWvx+Zgjcq81rVLj3mIY2bAV+7NZesZzcLTZiCPMCEan3UcLcdOl2bufcG4DuNHCRIoJUlen+sXc4jyFbrZI0rGUEHUh2+WXd+AP3DcrTAkGlwYJIC5iqIypTFIr/nS2gng6FkwWNLwd5ItvnaqbAKTJqfLo6Dcnc+htoYy/GLD2DU5A74ShjhdB/688CX33sPaXn1ur7Yy40z6mBKWVM8y/m7qF3BdzfRKvUnf5VmGdkekfmI+hnlOpoFxXJPoqItFIACeRigl/YjZdc9eYtqt6heLFTYHZNnF8vCKgE5uC67d1rJSL2Ej4Cuqvg4nQyRoCV/pUMfqu2H8wY6Ws3xE7tr/H8an8HZG8K/lcTYesG3x3AJnIBIPszX11LdD+jesfF3i6eVlvhxJx7tjAf+QEpBvwz2ii3SygE5iNps8Te5vAAPPznyZSY2V5FxCDIYq5GhRBuLGv8WJ6rXNuFKOh1otZrqanAknsMGYj36yT9si/DQsa3WoBTpLcsZHJ1DD8SePA0FqbVzG6eJgZW0bwbAMpIBG+6dCjnFuBeC+VAAaMeYH00KEKAnooN7Qd5VlxmEmkcP4Qv7Es8kgcB7ThFblrYiOShXCn6p1bwbqgVMklxejMyH2ShTOmEpGxg2yBNY7XMpz8WDB1e16pj/SV1Lc7HI2IMviMyOGL+1jUPVw+pMSfQcwE+G2HOflUdjFo2T+kdtzAuwvDWMAhtf6jhC9XJHWnvD6gUBpW2/BsfOFx5yyMGIqe89Npyn2TELz9yTgUmu2ABhCBMj4ljmNfTzzFw43WpTowUkrkdttZ3vosN5yu8HMXGIOE1cVJ50YAQ=="}]',
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01QZvNw7MYk93WX7Hr2DHYnA",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01QZvNw7MYk93WX7Hr2DHYnA",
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
            "output_tokens": 275,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 96, "text_tokens": 179},
            "total_tokens": 1152,
            "cost": 0.019762000000000002,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I'll read the validation file first, starting with the function around line 18 and the lines just before it. I'm leaving the tests for now since the user asked for the validation file alone.\n\n",
                    "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'm opening shop/validation.py to check the imports, constants and helpers that affect how validate_quantity handles zero, negative and non-integer values.\n\n",
                    "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
                },
            ],
        },
    },
)
