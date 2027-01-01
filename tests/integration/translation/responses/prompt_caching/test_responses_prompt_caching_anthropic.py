from dataclasses import replace
import json
from typing import Final
from unittest.mock import ANY

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.responses.bases.anthropic import (
    CLAUDE_SONNET_5_5_TEST_CASE,
    CLAUDE_SONNET_5_6_TEST_CASE,
)
from integration.translation.runner import assert_translation

CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQSowkKEAgSGAI4AUIIdGhpbmtpbmcSDOwQCAqgczGjZGBQDhoMT4bVPdH6VMFI48MwIjC029tj1Uerfhj93na2igkejc43fgJVSxspenJp"
    "9C9WIR+Pw8eVIU2u2oLaCRh9ZaAqwAgXjHbSSi1epawZB+b2WVRclEY69ZZaFJOtC+iA5VBnzI70bhzfYwUL2Bh9vuETb9UyiGNuXlEjTY73"
    "AUNWyLn1JGS1y4ZqwoN5u8TZV9zR7nnPoXTIdAlp8vWz0uyE2UgAlqyNX8XNEq2+CsK9R2RFskyXhd8FRSQ49QPj8e+Dcv0OLLpQrrPIa7Nv"
    "aG7A0E/5D/VEU94iC538mQ/Eh2NcwBS+gqCCGbeLhHMvmSZqDUp4s4kGMhBPILcAEx1f1FE1ZCsUSKTPMR91XJsarHkdOjgpgBx2yiNr7EAa"
    "qP8DEDTMIUZaM4rHuJfCIE2Gu/KOvBaCV5b8gl4HhvONjxfnRqoDkwB79hhB5kARXXcoYPigyJAebXTUKogtdfrLlqJ18KqFiq+gwLk2IP5v"
    "l78q3TNiDz4hWoMFdXeaffH2++6FscuZU3im68D2aSWzfUvJoG/5kqFvMKsMUMQ7JTRq8bwdy0Pzc38peH9hgy9OwYjShmmp/lX+8tH4Mpu9"
    "4ScwOx0oCKdlAJyFBd4I9kOJ03SM2bZI/NkWTZ11LrtLNqxUpdzESIuaPqcwpBlMQu09oKUthvL7rs5U4WhOD7V+l92UFphiR+hI2Wc+d7Ys"
    "kh5PgGpiIGxq5QpMGUOwgy/+/KyZcHc3EDAD4oY/BVpqc4zjjOdFOc6KvtKLn1lqZc47+XL2HxI0Kh7qPqCue3yArxkn16Jk+bdinaJPfVQI"
    "rKxIav0gWowtmxcjFOVYXRDzhlaqOfnGZOLDOwJ8TpESRBxKWJ3fYrUjLZjY6X9MdPWQQ88h/DsQijwqXNQFYs/hMOMqEYcW7oIMmbQXv/KT"
    "05nX5aMMo0AFD3Iych6bVwNC0b0S87wSolWLBBhnhYyEUJfAW6p28ARtLdkJlqrsOSupzMkKxTxjXafEbM0GcObF9FgaeDh/3gpG9ahFex8W"
    "MaBqIakbogrEeQrrt21DPgeb6lWsEMj6lEupfmY5a3Ch2fsKYIFmvvQ4JN9b5C0K7H3GFfH4qTclqTEegX4Gzm7tjuwQsv9INVilYVUkpMgo"
    "7JD52wVVtqSJqGgQ8xKLWXR1M5oMjGCE2bRhbgbVfMarvhJW17FJvS/7Yugcgxu/n/dhmo6pxFHlSujiPOBODr8fWPGJKwhpGqKdi+BUQyGF"
    "b41hPjRZEuyYSO7OdmqblZ4MlkHFLt7CfCvQQZePBvNyDniiCuwZBRgO3zlRO5VKVsom3KkzZfG+tsfzKwMMrNeN1sQ7udJsp2giBRN1wBu6"
    "LBYfs8ASv8Y1OEmFVew5/aByf7oGaH74DlxLi/E0cquY37LiUWl1iTx4SS13wv0NpMaU03X6ahmsEpdHbR2E2I8sBkn8F7b5ydnWpp9OT8Tg"
    "9tWMVfprteYjcVkJoKjkp4M7QG4jKSb3/2eofN44aPeX3KfkpbjkMONZkQ7A8z4o1ezDw2swOGVGUBgB"
)

CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_1: Final = (
    "CAQSmgcKEQgSGAI4AUIJbmFycmF0aW9uEgytCDiV0k0xcr3T9oYaDBoLSK23c8n6+DLIhCIwebnBjlb04xHa2geO2nvLWXbdL/mEVCXz+MjE"
    "oDSqFLe0Ivh+hn+mIUtg83a3B7NDKrYGXA1HllbZ1yM4570ouFk4bKliGKHWdi0coYw1u9YGlThcas5S7s1hL2+R1hqj0QBP/M/hDMFNbf/1"
    "T/idB+7QKbXFsYtonKoTlaQdwhXJehGZfIPNXFM7TYE8hB1KFnJpkJGLM2YU5j42Y1HL0kTh8lNvTdsl2GfF4elrtPAJjeAHEME2b4WfGEbp"
    "gJbPFJ6qPWOaVPJbYa7ZpdlOcGYviY9uiXDrXdUNkJx+fQgZ78pX5MIZPUeCkiGIDmxQJtuJC/961w9DEutBOy2KuaQHkuWDZqRCeFAzgW9s"
    "hmvT+jo5SxPDtn5E7KTt8DoDoClb6VNEGd+5BX9SSIfl39XyWKsrT7fs/dXDzicl4wUYbD527ZLWM6kJd3PpWcV6He3ltvELyXjYjCGv79+D"
    "pM87AwmmpkuYiuTyXrwdDBRfHSf00eoLyFzW/FZNYanwcbTTrReiW1ehhGivaLe1v0ppO2NLSHli2u1+xpdR8bK8Nn8J4q+QnCwON70fuqf+"
    "3sQLrspyOO7PlrpV2Ybq8Sng0dC0mBAAv7CpHeR1IaQPC936cfpL7bbB75/m15Pqy2R8A257/g3zZIA53oxwW2B3y/UNzL5m6XSzpmLaYmRM"
    "z4ahp50+rytQTCqjG0mr27g2vWerU8U+qqjyzTKrT795/CkVDQ2koodup6jLsfwx1W6bq5aJRVYUEY1ZJKywZylilmWrfTz8MZ4TajBx/yUu"
    "5X12jCdjzTOLVdGeOgD5a2lsxZzgU/Y9RgyzeT6RHKNnbjVUXaJa0g5K0MclCfVWFPhuIAwn2Gya/o6eF1k4Pebzr8aIOU8nY3YxXwN9hytO"
    "YCwxo4TF2eV8F9ttuBTezOFpJiG2VpvHIRh2/5AVVPxe1c2xWvZvciHHrH14G9rVxmoUzDraCoPiz2XUfCY7e58BRD+wOH3YFnf8uckCmHCj"
    "KFYclanFwFJyEfjwssCxcTZvC/AN2aATw4f5WQ1vow9uPO9wxkpc7af/VNQ2MPGB87BaVg/hTRhSgwJLSxZIOKUKMMJzJ/4rgAZRSIJawg33"
    "ONNvhW41/bXB33KXdqbvhVIZGkK1YGv8gjMlqIdTfdYDonWeGAE="
)

CLAUDE_SONNET_5_5_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_SONNET_5_5_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_SONNET_5_5_TEST_CASE.mock_provider_response,
        "id": "msg_011Cg32rEsFymVyWbaNmV7tB",
        "content": [
            {
                "type": "thinking",
                "thinking": "Since the files are independent, I can just read both in the same call, "
                "listing validation first to honor the user's stated order.\n"
                "\n",
                "signature": CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'll check `shop/validation.py` to see how `validate_quantity` handles "
                "zero, negative, and non-integer values, and also read "
                "`tests/test_validation.py` to confirm the expected behavior for zero.\n"
                "\n",
                "signature": CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01RoPyymXeGn7TS6uLnKMkzo",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_use",
                "id": "toolu_01Cv9tx97CJhxergPDGZLTxC",
                "name": "read_file",
                "input": {"path": "tests/test_validation.py", "start_line": 1, "end_line": 40},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 873,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 447,
            "output_tokens_details": {"thinking_tokens": 251},
            "service_tier": "standard",
            "inference_geo": "global",
        },
    },
    expected_litellm_response={
        **CLAUDE_SONNET_5_5_TEST_CASE.expected_litellm_response,
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Since the files are independent, I can just read both in the same "
                        "call, listing validation first to honor the user's stated order.\n"
                        "\n"
                        "I'll check `shop/validation.py` to see how `validate_quantity` "
                        "handles zero, negative, and non-integer values, and also read "
                        "`tests/test_validation.py` to confirm the expected behavior for "
                        "zero.\n"
                        "\n",
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": json.dumps(
                    [
                        {
                            "type": "thinking",
                            "thinking": "Since the files are independent, I can just read both in the same call, listing "
                            "validation first to honor the user's stated order.\n"
                            "\n",
                            "signature": CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": "I'll check `shop/validation.py` to see how `validate_quantity` handles zero, negative, "
                            "and non-integer values, and also read `tests/test_validation.py` to confirm the "
                            "expected behavior for zero.\n"
                            "\n",
                            "signature": CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_1,
                        },
                    ],
                    separators=(",", ":"),
                ),
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01RoPyymXeGn7TS6uLnKMkzo",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01RoPyymXeGn7TS6uLnKMkzo",
                "namespace": None,
                "status": "completed",
            },
            {
                "arguments": '{"path": "tests/test_validation.py", "start_line": 1, "end_line": 40}',
                "call_id": "toolu_01Cv9tx97CJhxergPDGZLTxC",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01Cv9tx97CJhxergPDGZLTxC",
                "namespace": None,
                "status": "completed",
            },
        ],
        "usage": {
            "input_tokens": 877,
            "input_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 873,
                "cached_tokens_details": None,
                "image_tokens": None,
                "text_tokens": 4,
                "video_tokens": None,
                "cache_write_tokens": 0,
            },
            "output_tokens": 447,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 251, "text_tokens": 196},
            "total_tokens": 1324,
            "cost": 0.0045653000000000004,
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Since the files are independent, I can "
                    "just read both in the same call, "
                    "listing validation first to honor the "
                    "user's stated order.\n"
                    "\n",
                    "signature": CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": "I'll check `shop/validation.py` to see "
                    "how `validate_quantity` handles zero, "
                    "negative, and non-integer values, and "
                    "also read `tests/test_validation.py` "
                    "to confirm the expected behavior for "
                    "zero.\n"
                    "\n",
                    "signature": CLAUDE_SONNET_5_5_CACHE_HIT_THINKING_SIGNATURE_1,
                },
            ],
        },
    },
)


CLAUDE_SONNET_5_6_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQSvAcKEAgkGAI4AUIIdGhpbmtpbmcSDA0/EVUdQa4UXW8FzxoMA5y51NFiRq6hvpcqIjD8utVui5o758IU8w0JO3eLBOgeA6kGB59+ofhX"
    "+J2Qn8xWgCWvJ8xYgGv8UfgzqfYq2QastvSeAKLvc+ZCA/VfiNKWeN/dAF5G7UjeSaTvucaVUE1NhLBewjMqZZsNROAoN0ZNS1jzJ5NgYG0S"
    "moPwxMZASaZKJg8rBDf5LpXAr3F2t+2br72VuyGZgdmsvi2hkm1Bsc8m7tUkfreeLf37a23pJ+/iNkkpXcC4py6errbong2QKp3r67Ek6jeq"
    "GEUH3GeX0erBjMBRUNyfbt2PmbfeAK3JUnY9QQFRFhzckottGSFQdB81txPiqYUMJimmrn3WbMVmm1yJT+9MuOGebwXezZxPLgXaYTy2m2wp"
    "xZaWm99zPrDK8I0X2Kj0quoMpErUJIjT8XhG/O0e3rvJ9ZPIh7wu/rf+YegePAAhJVGlwqXXjsTC7i/alkvVF+z9C5OTsN/XMzkT2WWQoAzp"
    "hmhJXgyL6K3lck0uP5mBdUITcUC4s764KiDMYTmOU+PB/Z1DhlC3OoQTA52GNrXmUfzxEGJfpUFnQw6np40UNJKqPbY4QSmv5x5sQF6v2wHJ"
    "8kdFOXPcZSeY3bNmvfl+YtmBHDP+63VB+sxA2Jjb12PNXgnpO7B8QgllDuSuFpafp/AS4Fj+k1PuwujjBB6uNa7RmdLCgmLG1Q7ijLkzaQeN"
    "rAx+G312QQzuS9qzLg6NZp9CLAWbDD97QeizIGeX6g3vbPpq08pNfDSSPBkRwQGgytYreKve2/LQcib47ZFzhkWoqI24MQJiwqBaGOxufVWE"
    "wjOaUl02r9XrCHAb5wS1ZRKMMHkfjpFSJH9tc3/vKQbWUBjzWfXUxukrrI7dPOVbmso91JZP0yv/HMdJHGZ00/iXnp09dBO4oomHOTvl6VJq"
    "+KjKrH02vTe/24Qv3v7zCv6nvJbgmG7VGT3OL0nV7iM0ox8yY6VlejvJYXU7/ltney7rWuLpGaeAb+/Z0zhq7tdC/hlAuVvDtzfUjL9Zdvk+"
    "o+pKKcwhOQR+kSH6rudRYABT6m708oA484E/x99vGStel87z6qvP4qr7LlO3BX4dgj3EB9prFtJaQJ+rv5T+xJ1k/vSOsaQlnu61904mxxTA"
    "TyAb4SjqsEJKbPV3FJLARP/feF+hIwA0KCmVi0kUZsnAuya3P8ZFJPNjjHgyVuPEFiX/QxZHOyuIfgrZwfbjX6sBhaGgBRgB"
)

CLAUDE_SONNET_5_6_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_SONNET_5_6_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_SONNET_5_6_TEST_CASE.mock_provider_response,
        **{
            "id": "msg_011CiGxYAx9NKszPN3vimM9g",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I'll read shop/validation.py, lines 1 to 60, since I don't know where the relevant code starts. The system prompt also asks me to say which file I'm reading before making the call. I should keep zero, negative, and non-integer quantities in mind when deciding what to look for. The user only asked for the validation file first, so I'll do just that read and nothing more, and no time estimate is needed.\n\n",
                    "signature": CLAUDE_SONNET_5_6_CACHE_HIT_THINKING_SIGNATURE_0,
                },
                {
                    "type": "text",
                    "text": 'Next I\'ll read `shop/validation.py`, where `validate_quantity` is defined, to see how it treats zero, negative numbers and non-integers such as 1.5, `True` or `"2"`.',
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01WF8M4S3enANEu3oNTWHbU3",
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
                "output_tokens": 257,
                "output_tokens_details": {"thinking_tokens": 92},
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
            "output": [
                {
                    "type": "reasoning",
                    "id": ANY,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I'll read shop/validation.py, lines 1 to 60, since I don't know where the relevant code starts. The system prompt also asks me to say which file I'm reading before making the call. I should keep zero, negative, and non-integer quantities in mind when deciding what to look for. The user only asked for the validation file first, so I'll do just that read and nothing more, and no time estimate is needed.\n\n",
                            "annotations": [],
                        }
                    ],
                    "phase": None,
                    "encrypted_content": '[{"type":"thinking","thinking":"I\'ll read shop/validation.py, lines 1 to 60, since I don\'t know where the relevant code starts. The system prompt also asks me to say which file I\'m reading before making the call. I should keep zero, negative, and non-integer quantities in mind when deciding what to look for. The user only asked for the validation file first, so I\'ll do just that read and nothing more, and no time estimate is needed.\\n\\n","signature":"CAQSvAcKEAgkGAI4AUIIdGhpbmtpbmcSDA0/EVUdQa4UXW8FzxoMA5y51NFiRq6hvpcqIjD8utVui5o758IU8w0JO3eLBOgeA6kGB59+ofhX+J2Qn8xWgCWvJ8xYgGv8UfgzqfYq2QastvSeAKLvc+ZCA/VfiNKWeN/dAF5G7UjeSaTvucaVUE1NhLBewjMqZZsNROAoN0ZNS1jzJ5NgYG0SmoPwxMZASaZKJg8rBDf5LpXAr3F2t+2br72VuyGZgdmsvi2hkm1Bsc8m7tUkfreeLf37a23pJ+/iNkkpXcC4py6errbong2QKp3r67Ek6jeqGEUH3GeX0erBjMBRUNyfbt2PmbfeAK3JUnY9QQFRFhzckottGSFQdB81txPiqYUMJimmrn3WbMVmm1yJT+9MuOGebwXezZxPLgXaYTy2m2wpxZaWm99zPrDK8I0X2Kj0quoMpErUJIjT8XhG/O0e3rvJ9ZPIh7wu/rf+YegePAAhJVGlwqXXjsTC7i/alkvVF+z9C5OTsN/XMzkT2WWQoAzphmhJXgyL6K3lck0uP5mBdUITcUC4s764KiDMYTmOU+PB/Z1DhlC3OoQTA52GNrXmUfzxEGJfpUFnQw6np40UNJKqPbY4QSmv5x5sQF6v2wHJ8kdFOXPcZSeY3bNmvfl+YtmBHDP+63VB+sxA2Jjb12PNXgnpO7B8QgllDuSuFpafp/AS4Fj+k1PuwujjBB6uNa7RmdLCgmLG1Q7ijLkzaQeNrAx+G312QQzuS9qzLg6NZp9CLAWbDD97QeizIGeX6g3vbPpq08pNfDSSPBkRwQGgytYreKve2/LQcib47ZFzhkWoqI24MQJiwqBaGOxufVWEwjOaUl02r9XrCHAb5wS1ZRKMMHkfjpFSJH9tc3/vKQbWUBjzWfXUxukrrI7dPOVbmso91JZP0yv/HMdJHGZ00/iXnp09dBO4oomHOTvl6VJq+KjKrH02vTe/24Qv3v7zCv6nvJbgmG7VGT3OL0nV7iM0ox8yY6VlejvJYXU7/ltney7rWuLpGaeAb+/Z0zhq7tdC/hlAuVvDtzfUjL9Zdvk+o+pKKcwhOQR+kSH6rudRYABT6m708oA484E/x99vGStel87z6qvP4qr7LlO3BX4dgj3EB9prFtJaQJ+rv5T+xJ1k/vSOsaQlnu61904mxxTATyAb4SjqsEJKbPV3FJLARP/feF+hIwA0KCmVi0kUZsnAuya3P8ZFJPNjjHgyVuPEFiX/QxZHOyuIfgrZwfbjX6sBhaGgBRgB"}]',
                },
                {
                    "type": "message",
                    "id": ANY,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": 'Next I\'ll read `shop/validation.py`, where `validate_quantity` is defined, to see how it treats zero, negative numbers and non-integers such as 1.5, `True` or `"2"`.',
                            "annotations": [],
                        }
                    ],
                    "phase": None,
                },
                {
                    "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                    "call_id": "toolu_01WF8M4S3enANEu3oNTWHbU3",
                    "name": "read_file",
                    "type": "function_call",
                    "id": "fc_toolu_01WF8M4S3enANEu3oNTWHbU3",
                    "namespace": None,
                    "status": "completed",
                },
            ],
            "status": "completed",
            "usage": {
                "input_tokens": 876,
                "input_tokens_details": {
                    "audio_tokens": None,
                    "cached_tokens": 872,
                    "cached_tokens_details": None,
                    "cache_write_tokens": 0,
                    "image_tokens": None,
                    "text_tokens": 4,
                    "video_tokens": None,
                },
                "output_tokens": 257,
                "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 92, "text_tokens": 165},
                "total_tokens": 1133,
                "cost": 0.0026652000000000004,
                "speed": "standard",
            },
            "provider_specific_fields": {
                "citations": None,
                "thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "I'll read shop/validation.py, lines 1 to 60, since I don't know where the relevant code starts. The system prompt also asks me to say which file I'm reading before making the call. I should keep zero, negative, and non-integer quantities in mind when deciding what to look for. The user only asked for the validation file first, so I'll do just that read and nothing more, and no time estimate is needed.\n\n",
                        "signature": CLAUDE_SONNET_5_6_CACHE_HIT_THINKING_SIGNATURE_0,
                    }
                ],
            },
        },
    },
)


@pytest.mark.parametrize(
    "case", [CLAUDE_SONNET_5_5_CACHE_HIT_TEST_CASE], ids=[CLAUDE_SONNET_5_5_CACHE_HIT_TEST_CASE.id]
)
def test_responses_prompt_cache_hit_anthropic(
    case: TranslationTestCase, gateway: Gateway, provider: SharedProvider
) -> None:
    assert_translation(case, gateway, provider)
