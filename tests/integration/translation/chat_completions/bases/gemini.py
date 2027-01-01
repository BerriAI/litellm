from collections.abc import Mapping
from typing import Final
from unittest.mock import ANY

from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.templates import CHAT_COMPLETIONS_REQUEST, CHAT_COMPLETIONS_RESPONSE
from integration.translation.templates.gemini import (
    GEMINI_3_8_FLASH_THOUGHT,
    GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
    GEMINI_GENERATE_CONTENT_REQUEST,
    GEMINI_GENERATE_CONTENT_RESPONSE,
)
from pydantic import JsonValue

GEMINI_3_8_FLASH_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "gemini/gemini-3.8-flash"},
    expected_provider_endpoint="/models/gemini-3.8-flash:generateContent",
    expected_provider_headers={"content-type": "application/json", "x-goog-api-key": "synthetic-gemini-key"},
    expected_provider_request=GEMINI_GENERATE_CONTENT_REQUEST,
    mock_provider_response=GEMINI_GENERATE_CONTENT_RESPONSE,
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "gemini/gemini-3.8-flash",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": (
                        "To check how zero, negative, and non-integer quantities (such as floats, non-numeric values, or "
                        "values less than or equal to zero) are validated, I need to inspect `shop/validation.py` next."
                    ),
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "provider_specific_fields": {
                                "thought_signature": GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
                            },
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "end_line": 50, "start_line": 1}',
                                "name": "read_file",
                            },
                            "id": "call_7668__thought__" + GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
                            "type": "function",
                        },
                    ],
                    "images": [],
                    "reasoning_content": GEMINI_3_8_FLASH_THOUGHT,
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": GEMINI_3_8_FLASH_THOUGHT,
                        },
                    ],
                    "provider_specific_fields": {
                        "thought_signatures": [
                            GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
                        ],
                    },
                },
                "provider_specific_fields": {
                    "native_finish_reason": "STOP",
                },
            },
        ],
        "usage": {
            "completion_tokens": 655,
            "prompt_tokens": 358,
            "total_tokens": 1013,
            "completion_tokens_details": {
                "reasoning_tokens": 575,
                "text_tokens": 80,
            },
            "prompt_tokens_details": {
                "text_tokens": 358,
            },
        },
        "vertex_ai_citation_metadata": [],
        "vertex_ai_grounding_metadata": [],
        "vertex_ai_safety_results": [],
        "vertex_ai_url_context_metadata": [],
    },
)

GEMINI_3_1_PRO_PREVIEW_THOUGHT: Final = (
    "**Analyzing Quantity Validation in shop/validation.py**\n\n"
    "Okay, so the goal here is pretty clear: the user wants to understand how the system validates th"
    "e `quantity` field, specifically how zero and negative quantities are handled.  My job is to fin"
    "d the relevant code and explain what's happening.\n\n"
    "The search results pointed to `shop/validation.py`, and specifically to a `validate_quantity` fu"
    "nction on line 18. Excellent! That's a direct lead.\n\n"
    "Now, I need to get a look at that code. To do that, I'm going to leverage the `read_file` tool. "
    "I'm thinking I'll read a block of code around that line – let's say from line 10 to 30 – to give"
    " us some context around the function itself.  That should give me enough to validate our underst"
    "anding of the user request.\n\nIn summary, I'm going to read the `shop/validation.py` file to exam"
    "ine the `validate_quantity` function, then I will call the tool.\n\n\n"
)

GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE: Final = (
    "ErAFCq0FAWkUfRNlFv/lCrWnTeRSJUQxveeFy7unSAIXuMtxRKgoOGMtvJFe+qjPDFHdUuZP3JdL5ppGcmh8B8rxQ2ixle8Z"
    "4kyuY1ZCCxoXUYj4al2xk6tKOKmB9Nwcyk8EMfl34HkY4wwzPdnHd5LiHDpdOG+LRDtvCTn0sIZ5vp7xEba4z/3OoSJkNZ5Y"
    "dhprkDwNqSEJrCujrSwejQlRBarfIBzKmIMsOuOVuX+jTOZjLjuY2BQ+WaFBze/Nkl3lqBEs1ItCelts/L+6SAFvuzeCdcrt"
    "ahBH6+t8M9ZPOCkWcvrCiuwi8xF3AzAhTdTfEcECHFB4HpiJbuPRGNWVNO+c0Xj1tti+oOM6hamlxxiNiE6qEu6fVGI/f14u"
    "9fPL5XpGla06CtB5YIo94WifNUdpaF1ydl1VNs7N/qJwH0glZmTqiNGuP3SyURtRg/S7TTIHp2dMyTYWc/baAl0p6g5vJuHd"
    "6vN3yBOa8jnUS7di1WKamCFnqKck8vmfXHGwiWsUVHn2SKrI/PKoWOTTw3uc3+Z37pRl/+L9SpNdbfecvOqTrqw12iVi38QY"
    "HEukvJu6FqlRQOvOt3wPbb/RAVStD0fpRTQnTkYrS/lI2inNGrDWWpPpi/0u7dWrzJFOGO/7jV+63BggBPplEVcEkCmZrrZC"
    "2XAsnjzTzAhPzgZ8kR0m0pvjq2lbJgREIeai4ygQ6q0OQkclZmQChISjtw1K/lSuuNlJCrwZFn9Xsp6JaJ6GrGkaJsbgCOOH"
    "bsDyGOba58qNXvvHq33A0km8GthfqiEoEwxLcHwyH3jDDnuYf+/XdqdckdXcMf1T9HcMF1xMhYdkjlYSgVP5iRMIJ/2R1WgK"
    "gXoTgXjLCfHUnUUjFFjpgJwEzqfd8M+7cJfS9tcK07Pu4FSmuZcbCuDX9w=="
)

GEMINI_3_1_PRO_PREVIEW_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "candidates": [
        {
            "content": {
                "parts": [
                    {
                        "text": GEMINI_3_1_PRO_PREVIEW_THOUGHT,
                        "thought": True,
                    },
                    {
                        "text": (
                            "I will now read the `shop/validation.py` file to see the implementation of the `validate_quantit"
                            "y` function."
                        ),
                    },
                    {
                        "functionCall": {
                            "name": "read_file",
                            "args": {
                                "path": "shop/validation.py",
                                "start_line": 10,
                                "end_line": 30,
                            },
                            "id": "call_1654638",
                        },
                        "thoughtSignature": GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE,
                    },
                ],
                "role": "model",
            },
            "finishReason": "STOP",
            "index": 0,
            "finishMessage": "Model generated function call(s).",
        },
    ],
    "usageMetadata": {
        "promptTokenCount": 358,
        "candidatesTokenCount": 60,
        "totalTokenCount": 568,
        "promptTokensDetails": [
            {
                "modality": "TEXT",
                "tokenCount": 358,
            },
        ],
        "thoughtsTokenCount": 150,
        "serviceTier": "standard",
    },
    "modelVersion": "gemini-3.1-pro-preview",
    "responseId": "2ybQaqy6Gd2i6dkPm82G2AU",
}

GEMINI_3_1_PRO_PREVIEW_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "gemini/gemini-3.1-pro-preview"},
    expected_provider_endpoint="/models/gemini-3.1-pro-preview:generateContent",
    expected_provider_headers={"content-type": "application/json", "x-goog-api-key": "synthetic-gemini-key"},
    expected_provider_request=GEMINI_GENERATE_CONTENT_REQUEST,
    mock_provider_response={**GEMINI_GENERATE_CONTENT_RESPONSE, **GEMINI_3_1_PRO_PREVIEW_RESPONSE_FIELDS},
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "gemini/gemini-3.1-pro-preview",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": (
                        "I will now read the `shop/validation.py` file to see the implementation of the `validate_quantit"
                        "y` function."
                    ),
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "provider_specific_fields": {
                                "thought_signature": GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE,
                            },
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 10, "end_line": 30}',
                                "name": "read_file",
                            },
                            "id": "call_1654638__thought__" + GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE,
                            "type": "function",
                        },
                    ],
                    "images": [],
                    "reasoning_content": GEMINI_3_1_PRO_PREVIEW_THOUGHT,
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": GEMINI_3_1_PRO_PREVIEW_THOUGHT,
                        },
                    ],
                    "provider_specific_fields": {
                        "thought_signatures": [
                            GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE,
                        ],
                    },
                },
                "provider_specific_fields": {
                    "native_finish_reason": "STOP",
                },
            },
        ],
        "usage": {
            "completion_tokens": 210,
            "prompt_tokens": 358,
            "total_tokens": 568,
            "completion_tokens_details": {
                "reasoning_tokens": 150,
                "text_tokens": 60,
            },
            "prompt_tokens_details": {
                "text_tokens": 358,
            },
        },
        "vertex_ai_citation_metadata": [],
        "vertex_ai_grounding_metadata": [],
        "vertex_ai_safety_results": [],
        "vertex_ai_url_context_metadata": [],
    },
)

GEMINI_4_ARGON_THOUGHT: Final = (
    "**Analyzing Project Constraints and Determining the Next Inspection Step**\n\nReviewing the projec"
    "t maintenance guidelines, I see I must strictly adhere to read-only operations, utilize the `cha"
    "t_completions` client for the review, and never modify files directly. Following the user's dire"
    "ction to examine how zero and negative quantities are handled—while also keeping non-integer qua"
    "ntities in mind—I have determined that I need to inspect the input validation logic next. \n\nTher"
    "efore, I need to read `shop/validation.py` to understand how these edge cases (zero, negative, a"
    "nd non-integer values) are currently validated before proceeding with any further analysis or su"
    "ggestions. I will now invoke the `read_file` tool for `shop/validation.py`.\n\n"
)

GEMINI_4_ARGON_THOUGHT_SIGNATURE: Final = (
    "Eu0KCuoKAVjVB3uhCaYP7uBe/weeUQCchL2Gey8HP17XAvbV6TQvekLAXEy2F1NSiFO/spkrh5TpqOeG4Xwrpke+65hl7e33"
    "mChul3n+rSI46zzOuzx/enXoYydQvMCUqOZfsm5fjAvqrxXnxF7kb2Jwa07+O93KrZ2Qp3ay78Z2xZDuvDtf5krUrB9Xza/r"
    "HGCCIjDIPzL8Jc+Y/3QgSZZpauL/UCeoYoZN1Z3vB209JEiTCj4iSJOHpIChFhSZyiBNwYpg+41ImwPNvEChSo1RY0ZH6Q8V"
    "WPIivC9HlTgF3ALlqZKWiugMlWUa3gGIGXisi3lrwpEVSxbvW8vF6yzkmQ5Kvp/eth9I+Kpot7ZfivBW0fmQsy0Yz0wx3LSy"
    "2SvaJZDyCMOssoTYEy2sX7wBKZYnowORBUFKrwFhzPiGKtM7Tv+GFVyLMeaOd/rMns1tQU3tzjc421uPilhS630oxxDBycQV"
    "IKvhP7VnugodtRjvoBoXAgO8ZGPPCvkE/Z2W3CSobhbxQUVFAqGtYxnYVSm8u8bswlNrXVfZZJa97nBTUKlGppyGE04Hju0w"
    "NhRCwn6tUVDte8+sv+giPNngceF6XbjuKCSWUb4ut9cDmUCMCSrD7yChBSGNLyt+frt4pRR0BIpYvTvuR8gUe30xYFuxoki+"
    "SsEW9z6U62p4j7tjC/8hbsCaf7CRwCw5OyYe6Q8+kg7HrojBL1rN0610npECjZoYTFS+gbJ9aMRSlr79A6Q8WtwdG/ntzzPx"
    "DVRkv+0zGl8osG8ITH/PlajRUsB9L/L0STRg9YZo2LfFnRhecMWjWEIsoJYpXjO9uRvuz7AAAWIp8+pRR6slR6xLLQFaFo8r"
    "ICNcjKEqZWvR2ldlsQhBangNnS2AhSNxNXP8sYNfEGyF7rm0BLhuteYoxis+eDAaomJSZZwTiKkp5qZrtfGZjdoASSbcsal/"
    "SrFAMH7J8FF6EFFK4jRDVEH7Ili4xV7dWrD9a7XRTi4n20zLo9MUiIcVNF7NbbpZo3gFZsxlUKGW0L3PE2AqD3gHWpPRuMuY"
    "r3Rign4mq3EbG8OlCCWolgXkgkBIh/gtlgszHzwZLHdUB7yKOluc/BrpDzsAiViNGlLspEL51ub7T6BCyh3Rg3PZatwNNtRU"
    "JvYWeKfWmEpLrHH16QdiDymjdgqwECQjn/DE3nJin70omAMxx0V6Tlo9fU1qzCXiUgy3GYC+0OBQ1wpfVw0lkdW1DNTyjZop"
    "PFq/bYjG7I7AqdBt1M5K9/xeX28s52aiKhoIJ4VOPurpzU9js0Mp2Amb1cvtHzlowVemhAwYZUfiGI7XSuHaTIGwdMbUyS57"
    "DU6PlipF6/XiH99uuM7J+odxg/d/WpoR3PBqLZwbtDo2YPm+gFCyO0OhtR5VWGRG3tegSe8Xy1bHFYC40Q68/O1UL8zdO9Qb"
    "k63BOi0qjscwNFgdBew59nM6Ig1Io6Wk9SIB3BrQu6uBdU07ke1DcdMjHpiIU0PFg2LzeObHoQXHL7kS0dGMp6etYsFTmhLg"
    "tg0zUIqIiad79zXbrG6RGzC5+paJGfnSbX1TfQqx12iepkAWqf/Ujia50tqEu//hO8MlVopprCmdvdQMPXOIW5p1aBh1J5l+"
    "j9rUadE4z/JLvEDQn0HFEupxzAgDpGuxtU15lC40HHFRhdlrp6Qs5yd6C6RDil6KWX/d7sjwg/I0VMshPj9hLmVfMW86GaWl"
    "IRLxP1WIsFFKQtTVqPQBAUjgUK1NwQGwcTXVRukfADaLwNA81NxpHAbPfkJRFoZD9djSXVfuR/C/a0G6mq+6ghpz9wyWB5jx"
    "+/DPPUlF4nAU490JV5R/Z8pJQWxm8v7c"
)

GEMINI_4_ARGON_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "candidates": [
        {
            "content": {
                "parts": [
                    {"text": GEMINI_4_ARGON_THOUGHT, "thought": True},
                    {
                        "text": "I will read `shop/validation.py` next to see how `validate_quantity` handles zero, negative, and non-integer quantities."
                    },
                    {
                        "functionCall": {
                            "name": "read_file",
                            "args": {"start_line": 1, "end_line": 100, "path": "shop/validation.py"},
                            "id": "call_2058725422014456546",
                        },
                        "thoughtSignature": GEMINI_4_ARGON_THOUGHT_SIGNATURE,
                    },
                ],
                "role": "model",
            },
            "finishReason": "STOP",
            "index": 0,
            "finishMessage": "Model generated function call(s).",
        },
    ],
    "usageMetadata": {
        "promptTokenCount": 417,
        "candidatesTokenCount": 67,
        "totalTokenCount": 767,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 417}],
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 67}],
        "thoughtsTokenCount": 283,
        "serviceTier": "standard",
    },
    "modelVersion": "gemini-4-carbon",
    "responseId": "cScxa7LEM8OijdoPhvXqkQM",
}

GEMINI_4_ARGON_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={**CHAT_COMPLETIONS_REQUEST, "model": "gemini/gemini-4-argon"},
    expected_provider_endpoint="/models/gemini-4-argon:generateContent",
    expected_provider_headers={"content-type": "application/json", "x-goog-api-key": "synthetic-gemini-key"},
    expected_provider_request=GEMINI_GENERATE_CONTENT_REQUEST,
    mock_provider_response={**GEMINI_GENERATE_CONTENT_RESPONSE, **GEMINI_4_ARGON_RESPONSE_FIELDS},
    expected_litellm_response={
        **CHAT_COMPLETIONS_RESPONSE,
        "model": "gemini/gemini-4-argon",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": (
                        "I will read `shop/validation.py` next to see how `validate_quantity` handles zero, negative, and"
                        " non-integer quantities."
                    ),
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "provider_specific_fields": {
                                "thought_signature": GEMINI_4_ARGON_THOUGHT_SIGNATURE,
                            },
                            "function": {
                                "arguments": '{"start_line": 1, "end_line": 100, "path": "shop/validation.py"}',
                                "name": "read_file",
                            },
                            "id": "call_2058725422014456546__thought__" + GEMINI_4_ARGON_THOUGHT_SIGNATURE,
                            "type": "function",
                        },
                    ],
                    "images": [],
                    "reasoning_content": GEMINI_4_ARGON_THOUGHT,
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": GEMINI_4_ARGON_THOUGHT,
                        },
                    ],
                    "provider_specific_fields": {
                        "thought_signatures": [
                            GEMINI_4_ARGON_THOUGHT_SIGNATURE,
                        ],
                    },
                },
                "provider_specific_fields": {
                    "native_finish_reason": "STOP",
                },
            },
        ],
        "usage": {
            "completion_tokens": 350,
            "prompt_tokens": 417,
            "total_tokens": 767,
            "completion_tokens_details": {
                "reasoning_tokens": 283,
                "text_tokens": 67,
            },
            "prompt_tokens_details": {
                "text_tokens": 417,
            },
        },
        "vertex_ai_citation_metadata": [],
        "vertex_ai_grounding_metadata": [],
        "vertex_ai_safety_results": [],
        "vertex_ai_url_context_metadata": [],
    },
)

GEMINI_3_5_FLASH_THOUGHT_SIGNATURE: Final = "ErkECrYEAWkUfRORlQ5j/gkLmyx08FVeIMgg57FJXrjcLwBlt9iuELI6Uc5h+NR/Vm+gEsbdZ5mgFTmKjPF9K/eft8IlXMKm6odJjQOgOYsbt2JHzANo0bpfTmlA6fIi0G2zLbvBVASA6Bdxu1aPQuO4voioQRwm2vomRxH1YbWp8sKXk0DBVbefosldrL0zLJFsi5dFYCtPvw0n9olPVgptHzEdiyXqG+63aPxTooARRQutUH0XWAKR0V+P7qWPt55QKlLaKQqKeBndg9JrEplJihg1sp++y+NAi18fsqXteUS2zIeDtdePGM/GS5oVibwE25zJoziPRdtJhGasFSaA7a3znhW9PF0pBIPAIRPKE4NsQ0FRhpy7ksIXY+0uJ4N+WPPejrtKK6z5x+P0tFkFP0ZNNPM8FZbir1ncVhVxkZS/wWmhc/8TZoRA9ghlTpYhHJ+C4fRVqQqnyRR3SDpVTzB4/sCjBlb434dTH0U3jB4h6V9b/Zx4k4pwUwZTNr2FfgOt2bR7u05DOa+H73OzsNG6zBnMYgBndQdRgk58+l4+UcZdpGKB0lkbHdfD2bminBypEmeJKNRpuc7Smuu0YxcZiY03tzzhHdrUmItqC39OEr2CzRcT9DjFpiWydo3ej9ZkEXeyxoMCckpMmGWh6xbjAnX9gkrPFmUE2rJqblDJWa51i6u/p9Y6ciCq6j4lAy9eBfULIRGQt9pKOXagltOnX0vR0MTDYgWe4dVDSzCI1TV7X/SQYjo="

GEMINI_3_5_FLASH_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/chat/completions",
    litellm_request={
        "model": "gemini/gemini-3.5-flash",
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/models/gemini-3.5-flash:generateContent",
    expected_provider_headers={"content-type": "application/json", "x-goog-api-key": "synthetic-gemini-key"},
    expected_provider_request={
        "contents": [{"parts": [{"text": "Say hello."}], "role": "user"}],
        "generationConfig": {"max_output_tokens": 1024},
        "system_instruction": {"parts": [{"text": "You are a terse assistant."}]},
    },
    mock_provider_response={
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Hello.", "thoughtSignature": GEMINI_3_5_FLASH_THOUGHT_SIGNATURE}],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 2,
            "totalTokenCount": 137,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
            "thoughtsTokenCount": 125,
            "serviceTier": "standard",
        },
        "modelVersion": "gemini-3.5-flash",
        "responseId": "4hjEav32Mt6P6dkPn5iDqAg",
    },
    expected_litellm_response={
        "id": "4hjEav32Mt6P6dkPn5iDqAg",
        "created": ANY,
        "model": "gemini/gemini-3.5-flash",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": "Hello.",
                    "role": "assistant",
                    "images": [],
                    "thinking_blocks": [],
                    "provider_specific_fields": {"thought_signatures": [GEMINI_3_5_FLASH_THOUGHT_SIGNATURE]},
                },
                "provider_specific_fields": {"native_finish_reason": "STOP"},
            }
        ],
        "usage": {
            "completion_tokens": 127,
            "prompt_tokens": 10,
            "total_tokens": 137,
            "completion_tokens_details": {"reasoning_tokens": 125, "text_tokens": 2},
            "prompt_tokens_details": {"text_tokens": 10},
        },
        "vertex_ai_grounding_metadata": [],
        "vertex_ai_url_context_metadata": [],
        "vertex_ai_safety_results": [],
        "vertex_ai_citation_metadata": [],
    },
)
