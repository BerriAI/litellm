from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.bases.azure_ai import (
    CLAUDE_FABLE_5_1_TEST_CASE,
    CLAUDE_FABLE_5_2_TEST_CASE,
    CLAUDE_HAIKU_5_5_TEST_CASE,
)
from integration.translation.runner import assert_translation

CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQS3gYKEAgSGAI4AUIIdGhpbmtpbmcSDEoUbRA8/sNqRoVoJRoMjpP0glsrmS7QMeraIjDxIxhKjyeY5Y65IZo5YTWEVqymcjH8k7a0mAjW"
    "bQoNTG9gw0R+WqIckDwWmnUrlFgq+wUl+/iw8hZ5IAryY71AHQuvdYaGuEgmN8jqzGujRvAeW4tw3zLG0td8x1lyoJk02iTU5aQV0wO5uO87"
    "wJqAEJ6bbheWT9m9l+M3tW9DOFsQMHYpj95wz6crrlZxzhBgMN7dZMzy+l+ATwMSxpQHX4FXRNAsz63J2tOADTeHSFXeP6Evn5abAhSiznHf"
    "ezSB2bRv6eBRVi7hDR2MgVJ1CEo5b2YtGroJPzVJxZRZpyHKg04dRkAUn0uQb+N5FxJ5I4v2phqqMLqpvDR8sU14Q91v7SstrT7NyRlAFhv9"
    "pzocddLhJkyHJpFctQr0D1k1oiyPCWpWdRVMEPrAybvkh6vVij2l6CP/kBfD8JUUulRCPO+xoyfAglQJsA4zc1gRCggBKbim+26oazBYat8K"
    "+1RO5iRzQe/gvs8DwQSPML/YWqzGK/qd1G7yJujaMnkBt9Jew44DQ/eUgKP5030zKd/ft+jmj8uu2PNP6zZrvZA5grdTSY6pSnu4X++1wE5r"
    "NExLgC/TJgDejVzCazAP9MsDnXz7nv+6yVytEsL//xOVq7s5nF0IYpNdawt1bAzNaHAnIMH8meeksDnnRJuBKt4mhg0nPgueOXgo7RLEUHWm"
    "MYakXV5wFNLY1oAUV4RpQJ+zF+/mJ/f7AHmghcxoPnPPPlISar3f9w00CQRVQjJDkm8ozxWyLN6AXhDQfQEDvYWPl33VaOcv7TpLAJ7HkWyk"
    "AJA8oB3LflgBJCSOXL67LGiGeSw8eR0bp89+Yux2C9MzORRvE8asjfl1W6NFWJzsvpNYcRYm0QREuNDRabg+mkcfwpDJyeaopSsNZLOMS7zq"
    "mwFMPrmW9CY+MJTxG0pQX1G8Ln59hhPu242z8l6wP1eqBbRzV54RMjE0wBGV7vfoPkqBzxGAj0Cr+/BeNbM4ne9k4pL9s5JYRsWhhhF1mkN7"
    "pFlOxz8cswlKkAaq/KnCWp2ptVgzxJazuokShk4hnnbwcdxaDVX2NynBGnmbcpfG8zso2GC52Ke+GAE="
)

CLAUDE_HAIKU_5_5_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_HAIKU_5_5_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_HAIKU_5_5_TEST_CASE.mock_provider_response,
        "id": "msg_011Cg37bzPpF6nmTd4cxR6zH",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll start by reading shop/validation.py to understand its contents, focusing on the "
                "first portion of the file before deciding if more context is needed.\n\n",
                "signature": CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": "I'll read `shop/validation.py` around the `validate_quantity` definition at line 18 "
                "to see how it treats zero, negative, and non-integer values.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01L2rdexX7pthHtxd9WR8UbE",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 876,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 252,
            "output_tokens_details": {"thinking_tokens": 103},
            "service_tier": "standard",
            "inference_geo": "global",
        },
    },
    expected_litellm_response={
        **CLAUDE_HAIKU_5_5_TEST_CASE.expected_litellm_response,
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read `shop/validation.py` around the `validate_quantity` definition at line 18 "
                    "to see how it treats zero, negative, and non-integer values.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 2,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                                "name": "read_file",
                            },
                            "id": "toolu_01L2rdexX7pthHtxd9WR8UbE",
                            "type": "function",
                        },
                    ],
                    "reasoning_content": "I'll start by reading shop/validation.py to understand its contents, focusing on the "
                    "first portion of the file before deciding if more context is needed.\n\n",
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I'll start by reading shop/validation.py to understand its contents, focusing on the "
                            "first portion of the file before deciding if more context is needed.\n\n",
                            "signature": CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
                        },
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "I'll start by reading shop/validation.py to understand its contents, focusing on the "
                                "first portion of the file before deciding if more context is needed.\n\n",
                                "signature": CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
                            },
                        ],
                    },
                },
            },
        ],
        "usage": {
            "completion_tokens": 252,
            "prompt_tokens": 880,
            "total_tokens": 1132,
            "completion_tokens_details": {"reasoning_tokens": 103, "text_tokens": 149},
            "prompt_tokens_details": {
                "cached_tokens": 876,
                "text_tokens": 4,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 876,
            "inference_geo": "global",
            "service_tier": "standard",
        },
    },
)

CLAUDE_FABLE_5_1_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_FABLE_5_1_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_FABLE_5_1_TEST_CASE.mock_provider_response,
        "id": "msg_011Cg37V6cvTmK19kQhSJPvQ",
        "content": [
            {
                "type": "text",
                "text": "I'll read the validation file to see how zero and negative quantities are handled.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01Gk8RXusGMKa2tw97hQjuzk",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 876,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 123,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
    },
    expected_litellm_response={
        **CLAUDE_FABLE_5_1_TEST_CASE.expected_litellm_response,
        "choices": [
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "content": "I'll read the validation file to see how zero and negative quantities are handled.",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 1,
                            "caller": {"type": "direct"},
                            "function": {
                                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 40}',
                                "name": "read_file",
                            },
                            "id": "toolu_01Gk8RXusGMKa2tw97hQjuzk",
                            "type": "function",
                        },
                    ],
                    "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                },
            },
        ],
        "usage": {
            "completion_tokens": 123,
            "prompt_tokens": 880,
            "total_tokens": 1003,
            "completion_tokens_details": {"reasoning_tokens": 0, "text_tokens": 123},
            "prompt_tokens_details": {
                "cached_tokens": 876,
                "text_tokens": 4,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 876,
            "inference_geo": "not_available",
            "service_tier": "standard",
        },
    },
)


CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQSywcKEAgUGAI4AUIIdGhpbmtpbmcSDOPjhJaV9ydYqBYXYxoMuRun/PuwhM/4YemiIjCFJEq65G8DWdgbr"
    "UM3vSYRXtpTGC6AWzw7tKmngQagZMgnw0ZN8birn/OjwPNT9xMq6AZkBlKjhmoJEzQuk3u17xGpQjwsYupjUs"
    "03uXmBgwBc3VTL6+B6wPMtpkiqeZYyB12N6esGg72wdzdB3fJOzCwpALB+aYPVc7pcHiFCoPqpXDssLnzQTYR"
    "GoPIc60FxcdrruWV3SdxziSDQKb4xx6+BkWujUakyxEiTd+YLTVlmFCiwyQ1dNv0wzLPxW2HtqKcOK7A0Hxcs"
    "DQwYuQvZwG8Hy2ZWF24rLNqnTJF28AVshfF2gVXvixUQlNjb6+AuRGMccLFvW8xS48Ohv8ARKZtow2/9zkmbm"
    "ck3QdLjzpB1u/6f190MEl553qhnX6hmb8Kr97d7r6zVtrqdQ+5N3FDODX3tDwr8lV90NFzetCnAQRPppW7B34"
    "cCuMsTuG8FWtgr5AM+R8CVgCIEgtNGLG6zKi09BFxfx59Uw7/r/ua5Ldv6VJNOGycJCaJTy6EoHgw25kXAyfO"
    "4sBXUgG1ACHU9cCn5iiCl3/Lwr83j4Eet3eIn7Pa7k4H/q97D+2kMPkPtokj75rVdDuMLtnqEmaKou2bVZuJn"
    "ZjFsbW2FZXKpMRKDF6an6DNgCqzkkkV3+sN7ph1JlxLM1EiOvaTftddNcw/3PvPiAy6CcdGHBgpdk06Xxo9XV"
    "vNEBSEjGLmN9QGrpjrhI34WhK7mwRVTXaechUortKgrcrsbJqdf9edELW7q5o4XXFn7bjyKWdnMVjvbprnk5/"
    "PONpOAm+Z4L9lQFUR1wG38HgUqj5UnPiFdSTVJ/BxI8SALkMD/lpT/EcEehlsbO4YdIrh6KlURLqwyQW/t7KO"
    "78Zg4N7O9YFAdoozmbm7PH6JdRznuddhIUVTDZH9blPDvglm1KjY5gHHbD7H4w097LoEKIEEP/SJa+3GRIvqb"
    "tabSrk5h9Y6GIv1Ixi4Uj7eKTPqJh0D3N5hPooJtI57hKsTI5WUb4olA5xmoH1h8dIXqX6eYWqiCMMx1olOg5"
    "y+UCZ4+26gEatkZ5KaDfyE6bnsSGj59ElMwABYnI+KMXn0DYXPlNudmlWdUD4TUkNP8OsAV9K61iJS9eVDQDF"
    "YoWA0m6+yGS7wPWG+k7ne0whXJGsfQuOhfQ9wj1eG+aGUu5ZuOeiZjOo2fVzP14n+FkGJg44HxizQkB0PBblJ"
    "uVALS7kqc8TjekueWVsDvbAiPnRgB"
)

CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1: Final = (
    "CAQSvQcKEQgUGAI4AUIJbmFycmF0aW9uEgwonoRwVMsUp6dWTAQaDBqhVkBA2Zka62IBuSIwVNdaM6f9FxXPn"
    "JEalmGcgulpX+OcRF+R3AcR+o4hqwgdHH9GamoJoQlSiWVUmbn6KtkGcl/w54tmeTNXUT9ggD3Ys/b3NBxnnt"
    "+1etw/OORg50dgOlxlcNIoOlqo9H6dBH6bQfG1acwKz8kmj2+fBSPLJdvhV9n/7/61pBismGCPJ6+xVC7ZiD3"
    "COHybVf6e5W4hY3Dumz/czmmCRYSXFXPuRLw/kKz/GfnAXAN27rdWzlB/vVpbfH9ZyPbPgQSsH/XAeL5mcjgU"
    "b5edm/bmx1nIz3nDaj1sJNMDWoFjPvZSEoBgqRuQT17B4uXJOYdvAKbjQj9fn4UymOmlpnqQ1Zqw1xO1T0Nfo"
    "bgjGK+z5H4fbNTZlOWd8nlNYUtBP9tLU7K17ROZp0fgx3X/j+7B7G8/P4Ahg4qbzvvOqitqU2LmFxMnCOgc2d"
    "shCApAqvxC/Haylcrqf9+HL/e0JarWyR2QhOvQ+AjwVqXPQavXXe6yJ75MDJIC5p0Lr6cPrTI3j+HlyW8qbqp"
    "HtX0MZgN872X3kJsCinN0eV8ke8VeTwL2Rjv/J48shYe9I9I/nwg9Z8EQ5C7RYr6EsKbbKzUnsBGWsLeLQJQ4"
    "hqgJZXIBBZKd1kikeZMm2zZc2YNL0p/5V5AovZZhPgYMYgLLSIJ+0GJr55yyzmywQOrSyuxN/03OB8rUI6BEs"
    "31hjQB5bzKxp8YLuvQmzaGhB+3QjLkoKeBQqhl8Z/y+zetwdsXpK4sfXUGBra47KGlpzRH2KmjuaWDImHNGCt"
    "cCHlzRdws77595ovGjbpQtMPHx6alJgYSNreBGpVCaXae73hHt9RnsGSx8tAExRF61K8Cq3mA4dfYU2GBWbvr"
    "WU2oT/epOFqebhKqplKJ2bsw/k35WAmD65CDhTMo7XIpd1FHcFObdqsFBdoR+K9Y7K+qZGZ9c03ihmb9FGnTo"
    "FhFH11CRo7KSxywzOi+C4fiNGMdBl2+cLe3QnAx5eoArhGICFvwFOqN++sH8bhpTOGpvi4kgjawsCWHOJKw51"
    "2BbmXzLpyfzIdlkt3Q3bdpSSBCQ/4LpxlrXdi5/RLclzd+cxS8EHmWfVPBXZB2U47RmUhS9W66Z95EN4LVRm8"
    "2wyOb4vZziK6TnPvtfWdnHrNfTXGNq7nv6lcjQlqS3hisxo+ypy8Dj6gmMHamlBahKBJCTF1JZl8nMUhNfRei"
    "Qiefa9PkYAQ=="
)

CLAUDE_FABLE_5_2_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_FABLE_5_2_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_FABLE_5_2_TEST_CASE.mock_provider_response,
        "id": "msg_011ChrMLow8AnPYsxMGfy8ca",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "I need to read the validation file first, so I'll open shop/validation.py with a read"
                    "-only call, focusing on the function around line 18 and its surrounding lines. The us"
                    "er specifically asked for the validation file alone, so I'll hold off on the tests fo"
                    "r now.\n\n"
                ),
                "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": (
                    "I'm reading the top of `shop/validation.py` to check the imports and helpers behind `"
                    "validate_quantity` at line 18, covering zero, negative and non-integer inputs.\n\n"
                ),
                "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_0193HgmiF6TAPUamyzoobHxt",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 876,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 311,
            "output_tokens_details": {"thinking_tokens": 110},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CLAUDE_FABLE_5_2_TEST_CASE.expected_litellm_response,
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
                            "id": "toolu_0193HgmiF6TAPUamyzoobHxt",
                            "type": "function",
                        }
                    ],
                    "reasoning_content": (
                        "I need to read the validation file first, so I'll open shop/validation.py with a read"
                        "-only call, focusing on the function around line 18 and its surrounding lines. The us"
                        "er specifically asked for the validation file alone, so I'll hold off on the tests fo"
                        "r now.\n\nI'm reading the top of `shop/validation.py` to check the imports and helpers "
                        "behind `validate_quantity` at line 18, covering zero, negative and non-integer inputs"
                        ".\n\n"
                    ),
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": (
                                "I need to read the validation file first, so I'll open shop/validation.py with a read"
                                "-only call, focusing on the function around line 18 and its surrounding lines. The us"
                                "er specifically asked for the validation file alone, so I'll hold off on the tests fo"
                                "r now.\n\n"
                            ),
                            "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": (
                                "I'm reading the top of `shop/validation.py` to check the imports and helpers behind `"
                                "validate_quantity` at line 18, covering zero, negative and non-integer inputs.\n\n"
                            ),
                            "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1,
                        },
                    ],
                    "provider_specific_fields": {
                        "citations": None,
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": (
                                    "I need to read the validation file first, so I'll open shop/validation.py with a read"
                                    "-only call, focusing on the function around line 18 and its surrounding lines. The us"
                                    "er specifically asked for the validation file alone, so I'll hold off on the tests fo"
                                    "r now.\n\n"
                                ),
                                "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0,
                            },
                            {
                                "type": "thinking",
                                "thinking": (
                                    "I'm reading the top of `shop/validation.py` to check the imports and helpers behind `"
                                    "validate_quantity` at line 18, covering zero, negative and non-integer inputs.\n\n"
                                ),
                                "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1,
                            },
                        ],
                    },
                    "content": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 311,
            "prompt_tokens": 880,
            "total_tokens": 1191,
            "completion_tokens_details": {"reasoning_tokens": 110, "text_tokens": 201},
            "prompt_tokens_details": {
                "cached_tokens": 876,
                "text_tokens": 4,
                "cache_write_tokens": 0,
                "cache_creation_tokens": 0,
                "cache_creation_token_details": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            },
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 876,
            "inference_geo": "global",
            "speed": "standard",
            "service_tier": "standard",
        },
    },
)


@pytest.mark.parametrize(
    "case",
    [CLAUDE_HAIKU_5_5_CACHE_HIT_TEST_CASE, CLAUDE_FABLE_5_1_CACHE_HIT_TEST_CASE, CLAUDE_FABLE_5_2_CACHE_HIT_TEST_CASE],
    ids=[
        CLAUDE_HAIKU_5_5_CACHE_HIT_TEST_CASE.id,
        CLAUDE_FABLE_5_1_CACHE_HIT_TEST_CASE.id,
        CLAUDE_FABLE_5_2_CACHE_HIT_TEST_CASE.id,
    ],
)
def test_chat_completions_prompt_cache_hit_azure_ai(
    case: TranslationTestCase, gateway: Gateway, provider: SharedProvider
) -> None:
    assert_translation(case, gateway, provider)
