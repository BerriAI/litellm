from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.messages.bases.azure_ai import (
    CLAUDE_SONNET_4_6_TEST_CASE,
    CLAUDE_SONNET_5_6_TEST_CASE,
)
from integration.translation.runner import assert_translation

CLAUDE_SONNET_4_6_SERVICE_TIER_RESPONSE_FIELDS: Final = {
    "content": [{"type": "text", "text": "Hello!"}],
    "usage": {
        "input_tokens": 18,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 5,
        "service_tier": "standard",
        "inference_geo": "not_available",
    },
}

CLAUDE_SONNET_4_6_SERVICE_TIER_TEST_CASE: Final = replace(
    CLAUDE_SONNET_4_6_TEST_CASE,
    scenario="service_tier",
    litellm_request={**CLAUDE_SONNET_4_6_TEST_CASE.litellm_request, "service_tier": "standard_only"},
    expected_provider_request={
        **CLAUDE_SONNET_4_6_TEST_CASE.expected_provider_request,
        "service_tier": "standard_only",
    },
    mock_provider_response={
        **CLAUDE_SONNET_4_6_TEST_CASE.mock_provider_response,
        **CLAUDE_SONNET_4_6_SERVICE_TIER_RESPONSE_FIELDS,
        "id": "msg_011Cg1SnrstCdzZPwmTk2qQa",
    },
    expected_litellm_response={
        **CLAUDE_SONNET_4_6_TEST_CASE.expected_litellm_response,
        **CLAUDE_SONNET_4_6_SERVICE_TIER_RESPONSE_FIELDS,
        "id": "msg_011Cg1SnrstCdzZPwmTk2qQa",
    },
)


CLAUDE_SONNET_5_6_SERVICE_TIER_THINKING_SIGNATURE_0: Final = (
    "CAQS9AYKEAgkGAI4AUIIdGhpbmtpbmcSDHZOJOFK5ZOKWkcQqhoMTyumbkLq9gUJP68GIjDRahGQ6i+qZwHldj3/scTC0N0ejBOB"
    "L5LZkj2gYU9IDA1JLu7kJyYARWzs2U223agqkQasHwb9qHfR3VKJksu2zCcw2VX4uIBLAby2jJLh4LgNT//f88i1EvW/nIy3c/tt"
    "7kvUZgiaNKvJMWVBDtwLP2DRI1oW189bgHIYsXeIcoAC8g32r6opyGG3qkSMyuhWezct5LZ+KJcbQDt/9OVMvQ5iqN5RH3YYxhOh"
    "s9HB5E51PLSxi+Hf9HUlVOLq1G9E2i+yfwegGww8QxWe/pJn2toOPLfdzFQq/SL5Pj8dCe2kBf1ogszAlX9ukCZhPmBnAGMeO24F"
    "ZjPbfl4GmKBzN6IEwkN8sJXit8XTxPkMIWk6oRuqDGMcnhU5aRt5KcB0MAm8tpOewtkxlJRByN5lT7hBqKVQt8xDImmPyo1Gb1Cp"
    "mLnTLeGloL6YB1CS1GUyRDHA+4oiseBV8zzXyYZtQFxh/zPNlnIDaJosrmTfcPX0t2gKfk3ENyxg9RuRRFTtr7+2rvB5W5tVq5e4"
    "imH8OWXLu6T9sfAkTshx7rVEsdFQd+4tzMix9sIznAmk7PPoJVWx2+bu7WD9Xdnm+/ZZubDD9SA0vKduQqUtDGTfG8KnKb8oce3L"
    "UHhMrz74LFTerj8o1ZoZGiBytPgw6MDKD7Enh5MlUnF31dVfRmCrW2QJ8i+dL3r90TSJ5mXsWmdd3pCzOPpXv53HR1Faxgwp3H3p"
    "2x3ImDYMQEJDMYPE3MTGrDdv+whZBjhMCcfuMZs036wJMTGdS7pI8EUAQSawhXs8AtgZOXURnUVJTPGaeJft6glHsmap5WzHlluF"
    "GND6oS1FStprVKeMkiytTE2Ze8WZBWgV21QfT7deS/y5DR1zSpmjgsWe+nhcvCs5zSo5gUKFR2VO2a0M+IKjo1uyr4Rxa/z6dINc"
    "o17Xfr/uFvUCvYArMk041fW9xIC5Dd+QPqC7unqHv4LqwH9yZMwJisxo0Uyc7ZO5cD3hpcqXQj0FWoD7Oi6lIpXErx6Rpj9nLp8+"
    "0qDazsFKe3qy+vp2AgGVZQ6cidfJ9TOFsDSzemjV2kS9QwJhPHkByuZ231eNc9I2J4QQZB7yLiZMZif0olKm0hgB"
)

CLAUDE_SONNET_5_6_SERVICE_TIER_RESPONSE_FIELDS: Final = {
    "content": [
        {
            "type": "thinking",
            "thinking": "I'm reading the validation file first, since that's what the user asked "
            "for. I still need to check how it handles zero, negative, and "
            "non-integer inputs before picking the next file. I'll read lines 1 "
            "through 60 to start.\n"
            "\n",
            "signature": CLAUDE_SONNET_5_6_SERVICE_TIER_THINKING_SIGNATURE_0,
        },
        {
            "type": "text",
            "text": "I'll read `shop/validation.py` to see how zero, negative and non-integer "
            'quantities (such as `1.5`, `"2"` or `True`) are each handled.',
        },
        {
            "type": "tool_use",
            "id": "toolu_01CMsGTfjZiCC6T6EpQkXx6H",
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
        "output_tokens": 232,
        "output_tokens_details": {"thinking_tokens": 79},
        "service_tier": "standard",
        "inference_geo": "global",
        "speed": "standard",
    },
}

CLAUDE_SONNET_5_6_SERVICE_TIER_TEST_CASE: Final = replace(
    CLAUDE_SONNET_5_6_TEST_CASE,
    scenario="service_tier",
    litellm_request={**CLAUDE_SONNET_5_6_TEST_CASE.litellm_request, "service_tier": "standard_only"},
    expected_provider_request={
        **CLAUDE_SONNET_5_6_TEST_CASE.expected_provider_request,
        "service_tier": "standard_only",
    },
    mock_provider_response={
        **CLAUDE_SONNET_5_6_TEST_CASE.mock_provider_response,
        **CLAUDE_SONNET_5_6_SERVICE_TIER_RESPONSE_FIELDS,
        "id": "msg_011CiJrAeJt66JMLSXzKdTAt",
    },
    expected_litellm_response={
        **CLAUDE_SONNET_5_6_TEST_CASE.expected_litellm_response,
        **CLAUDE_SONNET_5_6_SERVICE_TIER_RESPONSE_FIELDS,
        "id": "msg_011CiJrAeJt66JMLSXzKdTAt",
    },
)


@pytest.mark.parametrize(
    "case",
    [CLAUDE_SONNET_4_6_SERVICE_TIER_TEST_CASE, CLAUDE_SONNET_5_6_SERVICE_TIER_TEST_CASE],
    ids=lambda case: case.id,
)
def test_messages_service_tier_azure_ai(case: TranslationTestCase, gateway: Gateway, provider: SharedProvider) -> None:
    assert_translation(case, gateway, provider)
