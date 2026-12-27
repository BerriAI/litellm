from collections.abc import Mapping
from typing import Final
from unittest.mock import ANY

from integration.translation.case import TranslationTestCase
from integration.translation.responses.templates import RESPONSES_REQUEST, RESPONSES_RESPONSE
from integration.translation.templates.gemini import GEMINI_GENERATE_CONTENT_REQUEST, GEMINI_GENERATE_CONTENT_RESPONSE
from pydantic import JsonValue

GEMINI_RESPONSES_RESPONSE: Final[Mapping[str, JsonValue]] = {
    key: value for key, value in RESPONSES_RESPONSE.items() if key != "provider_specific_fields"
}

GEMINI_3_8_FLASH_THOUGHT: Final = (
    "**My Approach to Analyzing Quantity Validation**\n\n"
    "Okay, the user wants me to understand how zero and negative quantities are handled, and they’ve "
    "given me a specific constraint: explain my next move and then call a read-only tool. I need to b"
    "e careful to avoid making any changes. The overall goal is to review the project, so it's a good"
    " approach to use the responses client to keep track of the process. I also need to be mindful of"
    " zero, negative, and non-integer quantities in my analysis.\n\n"
    'The user specifically mentions "reading the validation file first." Let\'s start with `shop/valid'
    "ation.py`. I need to figure out how they are checked in the `validate_quantity` function, so it "
    "makes sense to examine that file. But before diving too deep into all lines, I should try to min"
    "imize how much data I read. Given that the tool's performance might become degraded when reading"
    " large files, I should consider reading only a portion of the file. To get an overview, I will r"
    "ead the first 50 lines to see if that's enough information.\n\n"
    "Following the instructions, I need to clearly state my next step before executing it. Therefore,"
    " I'll explain that I need to examine `shop/validation.py` to understand how the system handles z"
    "ero, negative, and non-integer quantities, focusing specifically on the `validate_quantity` func"
    'tion, then I\'ll use `read_file(path="shop/validation.py", start_line=1, end_line=50)` to read th'
    "e start of the file.\n\n\n"
)

GEMINI_3_8_FLASH_THOUGHT_SIGNATURE: Final = (
    "Er8KCrwKAWkUfROyraCcwrIYpIws/Jh5cMTrVJ2ShZLiHvXJuIq/KdxErXHBEeWq4H9FXkFOU5eZFSvo6lnkwhw09W+nukH2"
    "Jgcjan4KoNsFIGvNKhF/mT66xCr40t/LHRSIxu4o585L29auyheBJmh3cR4NjnZPYwLKzmnI3W2ePhcD5tjLU/pt6LOX4IBN"
    "jsDho8ep9wW2foJDkEorvAYRI8RiXJ2loNEjagJAaSo2Rt3URPz3KzvwKo8QlJAYGiQ+5eUkVnwcCsNs0NNY5+RVggqnJflK"
    "okqjOsaIXAxo2jupI4amtI+NpQ59K5TddnJ8eh+fiQSphB2Ex2AlhczWhoXbYqdkjRfYtXF1KiTO4w4L74ApYd7iMSm1Ix5U"
    "76yYiB5+sRaZYzuBIdD01O+SMqPXil9Ft73kzuH6CROVi5Xf3RMRAQvmuJcRYciprH0kcba7E2Z6c0v7Ht6kegzoWrpAtGgW"
    "hL2KTMewyWQF7IZmYLGoo20hniIliBs+7bLAPJ3DEsp1HU55dAsdvV1IwQZtFuqKffE7MB0uQws/snCf6w9mpCbVOYRVuzZe"
    "LTbWzar84bmsp1dfHGS2gOkvsi5fi8IUs/be9aK/budI6nkSXborMoESSG3Z5BTXgi5U0vJcS2FTO6oFMpE1lPBL/vIpPDKR"
    "ujjqtUT+QA89SJmLZDORPc3aLd36dEErhlSZ+9LYsU3EkKNruomCdiSrbClIRK50YYu/ocG9lXF4yhUp3dgKbMWCw9jGZv+a"
    "KPz8sXVgbXSm+zLuvtByXHSfiVmu7hP1Oc7BmdL+lJW03rgMAxtDb39rbP8l+5sm4EDJil9mcGGOYpcBSKRmDacoqk9D8AWG"
    "PwlYJ6L1EfsxKXQNFXa9l4kEv4QXn2d5BQnfCjFwsnolQmeSWP2XYh8O+R/YmhhFIAZhvzMctHnQ/XRRMnjADlpnM1mioyy4"
    "poDsUDKIyr92JvDK+T+1NRU/uQva9ScCF9YJCM3uLdxkocwx8eBN0hsOZYosrUq9FLL0+aNgHgybUyn4Kef197W4fht3yS2Z"
    "AUuNm4nM3VXRKlLgP3MYJnkOlBTVooyEoqC6raGH2RMdIegAs5JSIyd6xHkg8J2DaLhy+7WbpwqcHHCnM67sVyfRqQC9TP1a"
    "D0C0saoNL8sAZfHiDQPOLmvxt9z2+QpYeNZprWgGIGw5iZmLPexGHNLFd+i063HUpf5dYmjPwdL7970CW8PPQgjxW7OMOTlm"
    "Gkbf4YMsyiTrHbmVBjVPm3dA93q7wE3zsuhJ2icHkT7zlvHzz+nYtgJlWyoMtOPOjUunNM2pVXmMtXou0Rp0aR7YDIy9uqnY"
    "GIfBKYriMp/wL1apCyzih0EqcGhqNVspDDPJV0Slj3VKP7LaBTqz0LdTFo1WZAZNUZJW2sOHC8c9oXjNCM/o25qOPHowmzN9"
    "kWFBAtuetPHn5lD5PFvIdYMyjOtwRpFsPyAM8E6Nb7hP3pQnW8zvQ9YrfT6nqst39f5JHyjXh0HtVJgF+EjETS8H2EJSY3a9"
    "ExXPCRmCyXnKR9haJ95o+XRVMlJRucw9C34RwZ/po7oivV5jV+hSSOnTZuxx7rGH6md0ELhMKXO3PwaNE/s14SqOCBc9s9yj"
    "vGbC9fVe89KWNigVeejbIVlSs8uoHld9Bhespx8zZVheVQP9Oc9lVLXzmLteo4GNKkFYoJ7a5kCvx85vj9vAqKISOBuc6Vfu"
    "zH3cl8BYRVo5JiaxWRQxcTAtTbhH/RxOXHm+gc8gtdisilWLHaS13D0gmaq28gkUTCg="
)

GEMINI_3_8_FLASH_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "candidates": [
        {
            "content": {
                "parts": [
                    {
                        "text": GEMINI_3_8_FLASH_THOUGHT,
                        "thought": True,
                    },
                    {
                        "text": (
                            "I need to inspect `shop/validation.py` next to see how `validate_quantity` handles zero, negativ"
                            "e, and non-integer quantities."
                        ),
                    },
                    {
                        "functionCall": {
                            "name": "read_file",
                            "args": {
                                "path": "shop/validation.py",
                                "start_line": 1,
                                "end_line": 50,
                            },
                            "id": "call_23592",
                        },
                        "thoughtSignature": GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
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
        "promptTokenCount": 354,
        "candidatesTokenCount": 64,
        "totalTokenCount": 750,
        "promptTokensDetails": [
            {
                "modality": "TEXT",
                "tokenCount": 354,
            },
        ],
        "thoughtsTokenCount": 332,
        "serviceTier": "standard",
    },
    "modelVersion": "gemini-3.8-flash",
    "responseId": "-CbQavzyBouHz7IP-Ma2uQw",
}

GEMINI_3_8_FLASH_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "gemini/gemini-3.8-flash"},
    expected_provider_endpoint="/models/gemini-3.8-flash:generateContent",
    expected_provider_headers={"content-type": "application/json", "x-goog-api-key": "synthetic-gemini-key"},
    expected_provider_request={
        **GEMINI_GENERATE_CONTENT_REQUEST,
        "system_instruction": {"parts": [{"text": RESPONSES_REQUEST["instructions"]}]},
    },
    mock_provider_response={**GEMINI_GENERATE_CONTENT_RESPONSE, **GEMINI_3_8_FLASH_RESPONSE_FIELDS},
    expected_litellm_response={
        **GEMINI_RESPONSES_RESPONSE,
        "model": "gemini/gemini-3.8-flash",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": GEMINI_3_8_FLASH_THOUGHT,
                        "annotations": [],
                    },
                ],
                "phase": None,
            },
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": (
                            "I need to inspect `shop/validation.py` next to see how `validate_quantity` handles zero, negativ"
                            "e, and non-integer quantities."
                        ),
                        "annotations": [],
                    },
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 50}',
                "call_id": "call_23592__thought__" + GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
                "name": "read_file",
                "type": "function_call",
                "id": "fc_call_23592__thought__" + GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
                "namespace": None,
                "status": "completed",
                "provider_specific_fields": {
                    "thought_signature": GEMINI_3_8_FLASH_THOUGHT_SIGNATURE,
                },
            },
        ],
        "usage": {
            "input_tokens": 354,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 354,
                "video_tokens": None,
            },
            "output_tokens": 396,
            "output_tokens_details": {
                "audio_tokens": None,
                "reasoning_tokens": 332,
                "text_tokens": 64,
            },
            "total_tokens": 750,
            "cost": 0.0017504999999999999,
        },
    },
)

GEMINI_3_1_PRO_PREVIEW_THOUGHT: Final = (
    "Okay, here's my summary, taking on the persona you requested:\n\n"
    "**Navigating the Validation Landscape**\n\n"
    "Alright, before I dive into the core logic, I really need to understand how the system handles t"
    "he edge cases – specifically, zero and negative quantities. I've got a gut feeling those could b"
    "e potential vulnerabilities or, at the very least, a source of unexpected behavior. So, my initi"
    "al move is clear: I'm going to dig into `shop/validation.py`. Understanding the validation strat"
    "egy upfront is critical; it informs everything downstream. This will give me a clear picture of "
    "how the system is designed to handle invalid or potentially malicious inputs and will set the st"
    "age for a more focused review of the main logic. I'll read that file first.\n\n\n"
)

GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE: Final = (
    "Ev8BCvwBAWkUfRM62a1j2olCssVKs9GECDQ5L1C7yrRsGmPVGbcIm+MrafD721G6/xzw4hoxWRaLYt24NwcS8gLJMwZMKF2U"
    "xOKF2qPxQIrxVkY0JG8s9A1vVBlu4mNsDGoBMPLc3CEX/Wb7sJ8u/oaXz8n/4yWDc9NgLwxdpzrDH9An0fmu2MGpZ+rL1nHj"
    "E+ZoNp6gKpaiRe3MmdBF2+Oy3MI6JZQnU9C/T9InT2F6NyzdZMhqSXhTf5qddxt9XLeabg8TKO4+GLKlmjB/T9NBOP00fQqS"
    "rLtPHkoQgxhn3S0Qj5kDAOgNXvJM4lyhlGyWIfBuHNN3VI9LpfVMhKU2"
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
                        "text": "I will read the validation code first.",
                    },
                    {
                        "functionCall": {
                            "name": "read_file",
                            "args": {
                                "end_line": 50,
                                "start_line": 1,
                                "path": "shop/validation.py",
                            },
                            "id": "call_25410",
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
        "promptTokenCount": 354,
        "candidatesTokenCount": 41,
        "totalTokenCount": 429,
        "promptTokensDetails": [
            {
                "modality": "TEXT",
                "tokenCount": 354,
            },
        ],
        "thoughtsTokenCount": 34,
        "serviceTier": "standard",
    },
    "modelVersion": "gemini-3.1-pro-preview",
    "responseId": "_ibQasKwGeCBqtsP84vwkAk",
}

GEMINI_3_1_PRO_PREVIEW_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "gemini/gemini-3.1-pro-preview"},
    expected_provider_endpoint="/models/gemini-3.1-pro-preview:generateContent",
    expected_provider_headers={"content-type": "application/json", "x-goog-api-key": "synthetic-gemini-key"},
    expected_provider_request={
        **GEMINI_GENERATE_CONTENT_REQUEST,
        "system_instruction": {"parts": [{"text": RESPONSES_REQUEST["instructions"]}]},
    },
    mock_provider_response={**GEMINI_GENERATE_CONTENT_RESPONSE, **GEMINI_3_1_PRO_PREVIEW_RESPONSE_FIELDS},
    expected_litellm_response={
        **GEMINI_RESPONSES_RESPONSE,
        "model": "gemini/gemini-3.1-pro-preview",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": GEMINI_3_1_PRO_PREVIEW_THOUGHT,
                        "annotations": [],
                    },
                ],
                "phase": None,
            },
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I will read the validation code first.",
                        "annotations": [],
                    },
                ],
                "phase": None,
            },
            {
                "arguments": '{"end_line": 50, "start_line": 1, "path": "shop/validation.py"}',
                "call_id": "call_25410__thought__" + GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE,
                "name": "read_file",
                "type": "function_call",
                "id": "fc_call_25410__thought__" + GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE,
                "namespace": None,
                "status": "completed",
                "provider_specific_fields": {
                    "thought_signature": GEMINI_3_1_PRO_PREVIEW_THOUGHT_SIGNATURE,
                },
            },
        ],
        "usage": {
            "input_tokens": 354,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 354,
                "video_tokens": None,
            },
            "output_tokens": 75,
            "output_tokens_details": {
                "audio_tokens": None,
                "reasoning_tokens": 34,
                "text_tokens": 41,
            },
            "total_tokens": 429,
            "cost": 0.001608,
        },
    },
)

GEMINI_4_ARGON_THOUGHT: Final = (
    "**Project Review and Validation File Inspection Strategy**\n\nAs I review my instructions and the "
    "project requirements, I note that I must read the relevant files before suggesting any fixes, ex"
    "plain my next file selection, use the responses client, never modify files directly, and account"
    " for zero, negative, and non-integer quantities in my inspection process. \n\nGiven the user's exp"
    "licit request to examine the validation file first to understand how zero and negative quantitie"
    "s are handled—alongside my need to verify non-integer handling—I have determined that the next l"
    "ogical step is to inspect `shop/validation.py`. I will clearly explain this choice and then invo"
    "ke the read-only tool to examine the contents of `shop/validation.py` (specifically lines 1 thro"
    "ugh 100) to review the implementation of `validate_quantity`.\n\n"
)

GEMINI_4_ARGON_THOUGHT_SIGNATURE: Final = (
    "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"
)

GEMINI_4_ARGON_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "candidates": [
        {
            "content": {
                "parts": [
                    {"text": GEMINI_4_ARGON_THOUGHT, "thought": True},
                    {
                        "text": "I will read `shop/validation.py` next to inspect `validate_quantity` and check how it handles zero, negative, and non-integer quantities."
                    },
                    {
                        "functionCall": {
                            "name": "read_file",
                            "args": {"path": "shop/validation.py", "end_line": 100, "start_line": 1},
                            "id": "call_14245511821286001675",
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
        "promptTokenCount": 415,
        "candidatesTokenCount": 70,
        "totalTokenCount": 922,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 415}],
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 70}],
        "thoughtsTokenCount": 437,
        "serviceTier": "standard",
    },
    "modelVersion": "gemini-4-carbon",
    "responseId": "ficxa_DWFr_dm9cPuKGXoQw",
}

GEMINI_4_ARGON_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={**RESPONSES_REQUEST, "model": "gemini/gemini-4-argon"},
    expected_provider_endpoint="/models/gemini-4-argon:generateContent",
    expected_provider_headers={"content-type": "application/json", "x-goog-api-key": "synthetic-gemini-key"},
    expected_provider_request={
        **GEMINI_GENERATE_CONTENT_REQUEST,
        "system_instruction": {"parts": [{"text": RESPONSES_REQUEST["instructions"]}]},
    },
    mock_provider_response={**GEMINI_GENERATE_CONTENT_RESPONSE, **GEMINI_4_ARGON_RESPONSE_FIELDS},
    expected_litellm_response={
        **GEMINI_RESPONSES_RESPONSE,
        "model": "gemini/gemini-4-argon",
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": GEMINI_4_ARGON_THOUGHT,
                        "annotations": [],
                    },
                ],
                "phase": None,
            },
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": (
                            "I will read `shop/validation.py` next to inspect `validate_quantity` and check how it "
                            "handles zero, negative, and non-integer quantities."
                        ),
                        "annotations": [],
                    },
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "end_line": 100, "start_line": 1}',
                "call_id": "call_14245511821286001675__thought__" + GEMINI_4_ARGON_THOUGHT_SIGNATURE,
                "name": "read_file",
                "type": "function_call",
                "id": "fc_call_14245511821286001675__thought__" + GEMINI_4_ARGON_THOUGHT_SIGNATURE,
                "namespace": None,
                "status": "completed",
                "provider_specific_fields": {
                    "thought_signature": GEMINI_4_ARGON_THOUGHT_SIGNATURE,
                },
            },
        ],
        "usage": {
            "input_tokens": 415,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 415,
                "video_tokens": None,
            },
            "output_tokens": 507,
            "output_tokens_details": {
                "audio_tokens": None,
                "reasoning_tokens": 437,
                "text_tokens": 70,
            },
            "total_tokens": 922,
            "cost": 0.011800000000000001,
        },
    },
)

GEMINI_3_5_FLASH_THOUGHT_SIGNATURE: Final = "ErkECrYEAWkUfRORlQ5j/gkLmyx08FVeIMgg57FJXrjcLwBlt9iuELI6Uc5h+NR/Vm+gEsbdZ5mgFTmKjPF9K/eft8IlXMKm6odJjQOgOYsbt2JHzANo0bpfTmlA6fIi0G2zLbvBVASA6Bdxu1aPQuO4voioQRwm2vomRxH1YbWp8sKXk0DBVbefosldrL0zLJFsi5dFYCtPvw0n9olPVgptHzEdiyXqG+63aPxTooARRQutUH0XWAKR0V+P7qWPt55QKlLaKQqKeBndg9JrEplJihg1sp++y+NAi18fsqXteUS2zIeDtdePGM/GS5oVibwE25zJoziPRdtJhGasFSaA7a3znhW9PF0pBIPAIRPKE4NsQ0FRhpy7ksIXY+0uJ4N+WPPejrtKK6z5x+P0tFkFP0ZNNPM8FZbir1ncVhVxkZS/wWmhc/8TZoRA9ghlTpYhHJ+C4fRVqQqnyRR3SDpVTzB4/sCjBlb434dTH0U3jB4h6V9b/Zx4k4pwUwZTNr2FfgOt2bR7u05DOa+H73OzsNG6zBnMYgBndQdRgk58+l4+UcZdpGKB0lkbHdfD2bminBypEmeJKNRpuc7Smuu0YxcZiY03tzzhHdrUmItqC39OEr2CzRcT9DjFpiWydo3ej9ZkEXeyxoMCckpMmGWh6xbjAnX9gkrPFmUE2rJqblDJWa51i6u/p9Y6ciCq6j4lAy9eBfULIRGQt9pKOXagltOnX0vR0MTDYgWe4dVDSzCI1TV7X/SQYjo="

GEMINI_3_5_FLASH_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/responses",
    litellm_request={
        "model": "gemini/gemini-3.5-flash",
        "max_output_tokens": 1024,
        "instructions": "You are a terse assistant.",
        "input": "Say hello.",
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
        "id": ANY,
        "created_at": ANY,
        "error": None,
        "incomplete_details": None,
        "instructions": "You are a terse assistant.",
        "metadata": {},
        "model": "gemini/gemini-3.5-flash",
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
        "max_output_tokens": 1024,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": {},
        "truncation": None,
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 10,
                "video_tokens": None,
            },
            "output_tokens": 127,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 125, "text_tokens": 2},
            "total_tokens": 137,
            "cost": 0.0011580000000000002,
        },
        "user": None,
        "store": None,
    },
)
