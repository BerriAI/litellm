from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.messages.bases.anthropic import (
    CLAUDE_SONNET_5_5_TEST_CASE,
    CLAUDE_SONNET_5_6_TEST_CASE,
)
from integration.translation.runner import assert_translation
from pydantic import JsonValue

CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQSiQcKEAgSGAI4AUIIdGhpbmtpbmcSDJmy4nsZ6G9GGfujbxoM2xU6lMsHnAjRbgKPIjDCdWjR2/DWUdgGbUsetewZ+xbrYi08H7fVA3Md"
    "HGr39Zv/cIwTC3Joe9594mXMJ8MqpgbWIL0Gg3BkRvPNxSzamBJMdkjuwxZbY9RPkkXIDDJ3lVI7s/Rw2jZCsw+sFVRvzehlo9ifeweRgUtJ"
    "UQ7Jw5YAXvydQ6afPTlCb5vJuumrJVQtfa2HFER7FOvVmy188kWO/D14rX5YArunnOwN4Tr6WBp36YpACfopAW1H8ysC7qmxlp/C/gXhez+4"
    "dCtWb7wU89gE4VKp3VFLTihst3ZbXvqfyP9FFcocJGswk4P2SXO53DoxTQgrkt6apmWOXffk+Bsc/8POf0D0cfx9WspHgm26HhvbkB+aiN8A"
    "5ow0jT0QKvAOi/C0epWp/uuTII0GiMHy4pH4VQq37n2Abp1yWfHu5c1OvVtpOn7ySN3rX/xRH3+l4KCIVX06RrYaTWC3n9FzUBI/zr5hMfVC"
    "cPxDOFy3rU2Duz/S2yzbhjQIUqTnMEmB93vIfrSWmKXcK37/XTNvHC6HLNpTrIGVmoXvLMJ+k9JcAtvlgtPCEJHULVnruLpMODGuEhKU/CVi"
    "kLkK4dzUbhvGIfhb0JrInjP+rxERma3+1arv+FWw8OVdKskcpZB4w6oY0tyYo38sotyvp9G+ZZp+C0rGLoxnC8ZGF1OXQ3MPexY+krWw1TxT"
    "WRGtWSSC5xxqzBc5CLBy0D0dV2XLFPpMqqo5m6HkBErnSXLbrERDcMnUZv7/+WpvsIqNNwXgtwmnV5FpO95D0yRfs/ru2KOxxYI6RllfGrX4"
    "Rcfd+6umtvFTGIl0YkCoyXAMRplnGSXo5n0xQyXKm1ODptIFml5q/gr31UsdaTvxmbb3hBES+VWskDM+XXNcgS7nNBfyuTT9hnM7SHr1NOqY"
    "osZn2ZzSRAZqz8Nz1ZTC7UQLosjWgG90AxwnW4yXhjm2t8BKv82xKeqQwOeKrxBTzPi5+uPfLb3WFBfk2yHBAYz9obGkN/XPISGiTUsX5h9f"
    "M3MJOPuFjlToForJFiC14XK5bTJnE34jcVC86adk8rRmoYGVVNx1exFhj0Ewadtfo3z/G5Ufl2d1PC0xfzrtKMzJocR0X+ftm0lI39OLeSPo"
    "niP1PuAsUkGk467NXLgH0ulqiRgB"
)

CLAUDE_SONNET_5_5_CACHE_HIT_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011Cg32qgbJRU3vZX2TB6vPx",
    "content": [
        {
            "type": "thinking",
            "thinking": "I'll start by reading shop/validation.py since the user asked for that "
            "first, then move on to check the related test file after.\n"
            "\n",
            "signature": CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
        },
        {
            "type": "text",
            "text": "I need `shop/validation.py` first, because `validate_quantity` at line 18 holds "
            "the rule. I'll read the function and some of the code around it, in case there "
            "are helpers or constants it depends on.",
        },
        {
            "type": "tool_use",
            "id": "toolu_01U6Ch75cPbVpbpsBEyPP1AN",
            "name": "read_file",
            "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            "caller": {"type": "direct"},
        },
    ],
    "usage": {
        "input_tokens": 4,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 873,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 254,
        "output_tokens_details": {"thinking_tokens": 92},
        "service_tier": "standard",
        "inference_geo": "global",
    },
}

CLAUDE_SONNET_5_5_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_SONNET_5_5_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_SONNET_5_5_TEST_CASE.mock_provider_response,
        **CLAUDE_SONNET_5_5_CACHE_HIT_RESPONSE_FIELDS,
    },
    expected_litellm_response={
        **CLAUDE_SONNET_5_5_TEST_CASE.expected_litellm_response,
        **CLAUDE_SONNET_5_5_CACHE_HIT_RESPONSE_FIELDS,
    },
)


CLAUDE_SONNET_5_6_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQS1QgKEAgkGAI4AUIIdGhpbmtpbmcSDGyZlaLQKGIFRp8TExoMoTNvA/ljj4eNbF/FIjDVO+en/rjxIs3xEtPXwEbzrZfIn1KbSQc0Nf7C"
    "FPbD/zFxZ+AsQUepo/lz9RU/0Pwq8gd4mfCxcZwI0g/7XVPPmyN1UOHHOGpbhAR+o50H5VUi92UNVjLYAOHp/MVB0yFs1oP6KgOcAFnI+aNY"
    "T7yNxLKWqtgZnidvsP+OoFEwNbmU0jzj+pIPSYcG5sI0GECqrQEMsHHIdJPtSjsjwtoCMvyS6nt71voyUGm51S+nOLy8joQ7QP/jcGuRikQ8"
    "6RQbQmfIGqKeDYUNbRwB7L3SSNJatSFi4YdvwM/FA7yX7ZgBHL5Wi5U5nCMb1RKcHpX+Aamfet053k2rn8DIUPxwpONzgLJqqn9qPIc4w2gi"
    "mDaDwaOe6eQL7tQnhw1erUF090WQA1O0ufy24oerkr3lG7bTLaikkMM2/D0QY5oOy2/LSrH8u1IdiAuNSrdMV+EfLhYvN0nLrTDaingI7pFa"
    "72rGZkpQbP/crCvDBSsOSnElSOkpJb9KADRpoSI5q8zEVP8ezbXJUEQ93rT6FJOL2QFgw6ZAdaTgsZAFd775tHh6nARt+SBbAt2GEyXrAQC4"
    "maZAsF06VkCLsxMQy4ecbOPBRkjUERA90A8Ynvt68Vnx/Aes6ymKyKKk+uKDPhzmVgk/Ep9J4k9m/V3EkL7hxY/GImkXAmh9MuwcgsokBB83"
    "9rYH6NA69TY58/+lu/QZj0noe66talnmEKWYOmMvh5ne4Tu3jYouWnkKCvUthSUdOGGaywJLz/tHcqI7GlXVhNx3vm2vDQQblPj0UKPcZQk/"
    "6oPu7leVSliInJ3/fMs5ydRxF5I7H9LgskQTnzrJag4Sp0L+rjPNLEHrGjpYfwR9a9Ekn9+fTZ9KQrmFM9OKg4W+7Fpc+WkyVKyTZpv2EW2Q"
    "6/ptHRZcLb/QxVTLvEq9STgtxXZ382NmTvGzfQ3t+p+g+9FR36fX/VsWsnglXLbs7gv5OlKCqZM+RfmZYQnmdB0ZbxBsmYEKy6nLqsDYxt5d"
    "GL10LRLgsPysqOTI7D61Gc8uSoGW1pxQVK59sLVaJSpsbt63BOvxM4v/3TSwKRw05HYi3nozAJ/TVC2WvT3uiJvFSttBr42EeZqsQPe47clA"
    "bWnNMYLUiUK5Wny5CyMzuRzzx02yiMam5LyUGvYS+0PZtki6sM533tTKq5cEv6W/bGDLyNb4oDqD4vLy/Aj1ElAVNzkzb3b8HaqMg9arbBDy"
    "CK6aFLj3XjNZHTsWWabKb5+RpAUh+OCcetHtmgg2Jgapzwo+TWiM+AHGZBbONW5G7Wt+5P1w1YcMXws0o2XiXGip0slpR1zDT8GyE5OQqIIy"
    "GbJTVj3krdVuoIF4w4EImSwfVKK0sQR3f94m8PQP4UTlcZEmpZRO6cTRgSpTK9bGByR7fae2O/AhS+8/lRgB"
)

CLAUDE_SONNET_5_6_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_SONNET_5_6_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_SONNET_5_6_TEST_CASE.mock_provider_response,
        **{
            "id": "msg_011CiGxWy2Wf1osSonDdbg3W",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'm going to read the validation file first, since the user asked for that specifically, even though the tests could be read in parallel. I'll check lines 1 to 60 around line 18. After that, I want to consider zero, negative, and non-integer cases before picking the next file.\n\n",
                    "signature": CLAUDE_SONNET_5_6_CACHE_HIT_THINKING_SIGNATURE_0,
                },
                {
                    "type": "text",
                    "text": "I'll read `shop/validation.py` first to see how `validate_quantity` handles zero, negative and non-integer values.",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01D1d4uV53q3VTdedpcVoS7m",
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
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 872,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 263,
                "output_tokens_details": {"thinking_tokens": 124},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    },
    expected_litellm_response={
        **CLAUDE_SONNET_5_6_TEST_CASE.expected_litellm_response,
        **{
            "id": "msg_011CiGxWy2Wf1osSonDdbg3W",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'm going to read the validation file first, since the user asked for that specifically, even though the tests could be read in parallel. I'll check lines 1 to 60 around line 18. After that, I want to consider zero, negative, and non-integer cases before picking the next file.\n\n",
                    "signature": CLAUDE_SONNET_5_6_CACHE_HIT_THINKING_SIGNATURE_0,
                },
                {
                    "type": "text",
                    "text": "I'll read `shop/validation.py` first to see how `validate_quantity` handles zero, negative and non-integer values.",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01D1d4uV53q3VTdedpcVoS7m",
                    "name": "read_file",
                    "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                    "caller": {"type": "direct"},
                },
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 4,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 872,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 263,
                "output_tokens_details": {"thinking_tokens": 124},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "container": None,
            "stop_details": None,
            "diagnostics": None,
        },
    },
)


@pytest.mark.parametrize(
    "case", [CLAUDE_SONNET_5_5_CACHE_HIT_TEST_CASE], ids=[CLAUDE_SONNET_5_5_CACHE_HIT_TEST_CASE.id]
)
def test_messages_prompt_cache_hit_anthropic(
    case: TranslationTestCase, gateway: Gateway, provider: SharedProvider
) -> None:
    assert_translation(case, gateway, provider)
