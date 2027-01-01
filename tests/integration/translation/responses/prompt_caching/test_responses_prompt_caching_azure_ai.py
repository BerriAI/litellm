import json
from dataclasses import replace
from typing import Final
from unittest.mock import ANY

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.responses.bases.azure_ai import (
    CLAUDE_FABLE_5_1_TEST_CASE,
    CLAUDE_FABLE_5_2_TEST_CASE,
    CLAUDE_HAIKU_5_5_TEST_CASE,
)
from integration.translation.runner import assert_translation

CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQSigYKEAgSGAI4AUIIdGhpbmtpbmcSDN/XoZMwEppAeWDGmxoM/11DgkoGMFpDINNAIjCfFDmj3tewcz8c9UjL+01psTk6E1rlkSIYmcJH"
    "Hx6XtPWsgJDUgKSz2IfPM/CADUMqpwUIur1FUoHdWfUasx1dqp3FuKO96MPj2UY+TH5Youusp0VbxMwTm1f03+bmK6mZkZkmgwk5qRgj56vT"
    "p6vd99GSvO3AOVdjBQrAU8m1VT1Npw1cDxDa2a0TZPxJDaAt6j2M0ujvcNHE+d3KEFsC4HTJA6qIlYJrgbuOYH90PhqVCh7TjlEpNQ/OMZ/l"
    "vSVBVvxVugSXAn01U1fhPE40RYuQxFzoAa5v0wvHzEjVOFV+piv/Wbm4QkNVxQ3OmEGuFwLAwK18XHQjqkqchQDctMJIiODTCu2s8mtTXGfX"
    "fC2Zowpyt+k8csmXbZa0QVaVY8EpmmaDv2aeunUgiPehivaXJHBl1fJA9UB9XxmQhfappJHNHvHS78GcFfRRflv4TrcpVBUFYzoerw3PKN2U"
    "vkaAwV0MlnLeOoAPsG0UcJm+ETTfh/ZbR74vPBDiFy3BSmsqQHjbBk4OGUsV15/9+/2ftIkv/2+j+4kP2wZDlMTHAwY7nNwBhdgjpdJ1Ty8K"
    "/PnzHGjNocCjLIaupO85mXFPXBLY5vsS2tq4OirPRHFrrsYOKIMY49oBVGAYcRxgFh++Zc2P7ENgrGB1AuPJmTmIN2srt2kjXfdldffHRina"
    "GeImXB1+G31+7CHmZvzeicDCUa8V3rl1h2eXufnHT9ZoGBERbzfPzW/f99EWT4UxTrPO6beZR5U7KxS6gb+B48j+6NvOuVsIOQfCt4wUxaHQ"
    "W3w8mBXZrmjxcZzRq7sgDu47pvb33GddMF22wY6ZKy9i1bfCqxewdM9CdAJATJ6U+YJDwg1bqon5D+LjernnjPgk8pXpIWewLdt0kHVAFQQz"
    "o4xTC0ofJp3L8/xNaxwmLFJ6P43o7VHsxWRKmGq/6XSJQJv9psAnccAhIF4dWxMaMHioSfj1GAE="
)

CLAUDE_HAIKU_5_5_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_HAIKU_5_5_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_HAIKU_5_5_TEST_CASE.mock_provider_response,
        "id": "msg_011Cg37cq1Hecba5uoPsLUid",
        "content": [
            {
                "type": "thinking",
                "thinking": "I'll read shop/validation.py to check its contents, starting with the first 60 lines "
                "or so since I don't know the file's full length yet.\n\n",
                "signature": CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
            },
            {
                "type": "tool_use",
                "id": "toolu_01MnZE6CSPdC7bHqEiAaKehz",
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
            "output_tokens": 175,
            "output_tokens_details": {"thinking_tokens": 75},
            "service_tier": "standard",
            "inference_geo": "global",
        },
    },
    expected_litellm_response={
        **CLAUDE_HAIKU_5_5_TEST_CASE.expected_litellm_response,
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll read shop/validation.py to check its contents, starting with the first 60 lines "
                        "or so since I don't know the file's full length yet.\n\n",
                        "annotations": [],
                    },
                ],
                "phase": None,
                "encrypted_content": json.dumps(
                    [
                        {
                            "type": "thinking",
                            "thinking": "I'll read shop/validation.py to check its contents, starting with the first 60 lines "
                            "or so since I don't know the file's full length yet.\n\n",
                            "signature": CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
                        },
                    ],
                    separators=(",", ":"),
                ),
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01MnZE6CSPdC7bHqEiAaKehz",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01MnZE6CSPdC7bHqEiAaKehz",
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
            "output_tokens": 175,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 75, "text_tokens": 100},
            "total_tokens": 1052,
            "cost": 9.662999999999999e-05,
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I'll read shop/validation.py to check its contents, starting with the first 60 lines "
                    "or so since I don't know the file's full length yet.\n\n",
                    "signature": CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
                },
            ],
        },
    },
)

CLAUDE_FABLE_5_1_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_FABLE_5_1_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_FABLE_5_1_TEST_CASE.mock_provider_response,
        "id": "msg_011Cg37VYYdzvnhETMSHzcVV",
        "content": [
            {"type": "text", "text": "I'll read the validation function in `shop/validation.py`."},
            {
                "type": "tool_use",
                "id": "toolu_01SamuxVRxpP9kLotKTnYMfn",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
                "caller": {"type": "direct"},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 873,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 119,
            "output_tokens_details": {"thinking_tokens": 0},
            "service_tier": "standard",
            "inference_geo": "not_available",
        },
    },
    expected_litellm_response={
        **CLAUDE_FABLE_5_1_TEST_CASE.expected_litellm_response,
        "output": [
            {
                "type": "message",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'll read the validation function in `shop/validation.py`.",
                        "annotations": [],
                    },
                ],
                "phase": None,
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 40}',
                "call_id": "toolu_01SamuxVRxpP9kLotKTnYMfn",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01SamuxVRxpP9kLotKTnYMfn",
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
            "output_tokens": 119,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0, "text_tokens": 119},
            "total_tokens": 996,
            "cost": 0.00620825,
        },
        "provider_specific_fields": {"citations": None, "thinking_blocks": None},
    },
)


CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQS2QgKEAgUGAI4AUIIdGhpbmtpbmcSDHZnPGfzQfHP7Ij/xBoMdZSZFimpCgObc6IaIjB1Bm0qzNi880E8O"
    "1u/UcPhKw5DbZefrZLIwddfhOBAQ/fOWfCQe8WAiZuqyQ4u9iIq9gdumgeIRQ4zVjKQohD8gr3ZPNXTrnnjKy"
    "6FIgTGWKX/owzsWXIh+yKvU/FRM4R3oFSnYR1uTeFjt6CyqnE5ErcX6b6qt/6TfxeR3ayXrX31GFfG88GfAWu"
    "DBCs74bW2CD422iAKtQHrdm6B9RqXttGq8Wui9x7KRc4BF5cJC967LiYEdRoJN6JoAJnvhRcw0rSatxwCrQpG"
    "SsArQoyeY5HHXVBmv9fDBaWGlKv+U+4sjNMi7m5sLI1HJPYMaGERBfrQT+wVW9iVEprXEb6cVlg48Xxet+C5S"
    "2D0378acVa0Pec6KqkSXnOYGi0cdmnftj+Is3HOSNgT5bR44pj/5lEU7tE8qQlE3t+VA7VZ34+bnKsQlARkP8"
    "u+BaPzD5wiGCUAoD2APVxfGNCgjAFRN3fVkmVC6YJTsPNT3puGCxY2xZwaGV9D7ZXiRgPCULJG5ZzQAlm+3r7"
    "8+1dTsiBJzMQdzwCPT5/bndjl+cS7VmiDsZptfZT79okCGvGv+wxe2LhtqxiSLQYr+IsUpHGYIdR5hojVfTw+"
    "K//MzfP+iuEuu1OjpcwbuTNZrPmDBH1c+CYYWPX5856Z5pDa/nNyEH+fRoOLtaHX9mUOBZbZnGS95xX0pjCcb"
    "EGi8m4vTiZBynPb5oYNRX1jRNIyO2c/Gy1OWbwG3JwpqPrPi+JNXBdEtERY1bQNJk4Qt2xHldFhNyjxpNfww4"
    "rjYQBOQYanIHkT1eH3fNFTR3z+ucJe4jY3wiQlsZlXkKFCsZ+lCJd8w7QVwbjkEQSTFExLr2FfXEMTVnyx0V9"
    "3687FgbHSMeMyGdA8RAdGeEVTpfZDA4HdjV+U1Fg0DPU3Bme3fQfqFAuoLJvLuOnHtPVQuLFTYmXmSqXdKhyY"
    "STk0LsEXWXDTRPJuZJ4lXzCaky/47ALiELtFdv6o7igeKoeRBvFwQ8v3GcuCB1cfPt5ww28BdyUxmxUKQTfNE"
    "OrrIZy8A3KDwniabcERKSSeRSxVMXi5g0GaGPU32JpY1OqjmgGj+1ToyOchuQvY/OHb26CwWu6fc7DSqpTkD6"
    "CraYrKTCzzhAnEzzOpEvYaBzksFZfTSF2MEdRx+cHoEIoiJgJjzMbpUV8Y1kY36LrjqoooidbZwoTMMbW0Zio"
    "RpNIBj1SpPni9vFH+ViVUurK65LWf3K3hvUKlVRfaa+CGTLinygXZj3bgs2cF37Ew7rHCz7tFjWN5W8etaC07"
    "CSsDpp5KjEYRyD3f2XN0eb0uUxWgXUV/ePfwmGbm4+EEWOV8JnoKH5oQTggr51t3WWSuQGexv4JJKJBbtzV2Z"
    "DyRutPrPwGwpcmEFZxk5D8+O0MME+fcyQDM5D5TVcPuQ9sYAQ=="
)

CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1: Final = (
    "CAQSjQcKEQgUGAI4AUIJbmFycmF0aW9uEgwCbw7Vu/Csj8NDZxsaDH5NUL2Wo0S5CAYaQyIwNqO1Qn8KLbUNe"
    "OQsJDvMQIAwxIXVTQvRtEDr0ZkgzggUnHpQiT3TtRktQPEjtIUWKqkGoOFN2lU2XXRFd0SmwIm+FjLhFuLpa1"
    "A+ViNyesH3DSOdYOD8k2u3PqdA7gr5UhASeC88g6oCDOl9XvNSFFapqjwd3lxrOb98yAXyN1QPoLQED0LlrMT"
    "T0LmehbSg497Q5p/OXdiPSIUyHKJ5fSHLRt6dP7XzhrBm46m2eK8majVFcJseMbhrlIrCQ3K5dR/keqwOMTEQ"
    "Mr6s1lqcTSAA9zinfuBcyVXJpD9vpQbSjXm7PIJ7D4+p3MpSHQ0AIGF/vwY/cik9UFFAaPwHdY2doTkDbCJtZ"
    "1izqAPVKaXnbYR3LsSf+tWqzZwjkJRw6K6T8RDmiZUnE6XY4nv1uLbntfQFIlFaVDgqUsRlTWYunRR85GB1+L"
    "Eb0CzjbRi5g+xM4XZQW6yia+elMFqYp5xxk/WAoP6LUpFp4mwD0A4gCCLxc6GDHPexziHJJA6QRZpC7s7dlvC"
    "sG4MFQakGRZ6BkbadyNdnnwQWQC9gxOpDKDcx1RHuUGXKxxAOsbN0Lor6wnqqmpQ49BB6imrrStOe3sawHN2H"
    "nHiaWmVlI5LDW1QqgQqIvUW/TW85Vs5oAbuIbJVhJq+KUt+EkdidSgLXKVP0bcp90Shh7X1peaN3LskjF7P47"
    "LK56HcyE7la8dPYxxcL4JHb1GZUHeumCyptDwRDGRd0ZbHtpv5NquszSbvwxX4wwUwSpTbZStYge/JUfA7i/k"
    "fB30Cf5xbJLclFuHQIQFWJlL5qhyoSm6kIaKayki126elej5VnF7M8VeoY3jEqVwRxmp/J5ZAtJio6apxuiAD"
    "rosYLRWSpAmS5c0dfFXp59/V8olvrJTcnHvm+QO4zL1K5CUO0wfA5PDncxPcCRs2AC6rvqtxEyxR46rdYcr0P"
    "RbjyAEYyn/6S09LlyofI3L8i76feTxG3uJpILJM2z3dSWHkeLdqpI8CQOhHm2lpG8O9bn17gYqyRLf+kLrbD3"
    "Lo+hYIn/3rHhtvacvwzV9ztKOmPNpIdPdB2cuVRv4cMeRA1WVvhNAvFBSVtPP8oCuPuZUTnHehveyHp1t5FAB"
    "4ozCT5M1dRODvJIVLV1LOGdsZeIrYYAQ=="
)

CLAUDE_FABLE_5_2_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_FABLE_5_2_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_FABLE_5_2_TEST_CASE.mock_provider_response,
        "id": "msg_011ChrMMjL5f6jd6sQxNXvCW",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "I'll read the validation file first, shop/validation.py, focusing on the function aro"
                    "und line 18 with a range of roughly 1-60. The tests file could be read alongside it, "
                    "but since the user asked for validation first, I'll read only that one for now.\n\n"
                ),
                "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": (
                    "Next I'm reading shop/validation.py, where validate_quantity sits at line 18, to chec"
                    "k the imports, constants and helpers that affect zero, negative and non-integer quant"
                    "ities.\n\n"
                ),
                "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_01UEHhHm6LaMz9FrziWGheSv",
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
            "output_tokens": 321,
            "output_tokens_details": {"thinking_tokens": 143},
            "service_tier": "standard",
            "inference_geo": "global",
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **CLAUDE_FABLE_5_2_TEST_CASE.expected_litellm_response,
        "output": [
            {
                "type": "reasoning",
                "id": ANY,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": (
                            "I'll read the validation file first, shop/validation.py, focusing on the function aro"
                            "und line 18 with a range of roughly 1-60. The tests file could be read alongside it, "
                            "but since the user asked for validation first, I'll read only that one for now.\n\nNext"
                            " I'm reading shop/validation.py, where validate_quantity sits at line 18, to check th"
                            "e imports, constants and helpers that affect zero, negative and non-integer quantitie"
                            "s.\n\n"
                        ),
                        "annotations": [],
                    }
                ],
                "phase": None,
                "encrypted_content": json.dumps(
                    [
                        {
                            "type": "thinking",
                            "thinking": (
                                "I'll read the validation file first, shop/validation.py, focusing on the function aro"
                                "und line 18 with a range of roughly 1-60. The tests file could be read alongside it, "
                                "but since the user asked for validation first, I'll read only that one for now.\n\n"
                            ),
                            "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0,
                        },
                        {
                            "type": "thinking",
                            "thinking": (
                                "Next I'm reading shop/validation.py, where validate_quantity sits at line 18, to chec"
                                "k the imports, constants and helpers that affect zero, negative and non-integer quant"
                                "ities.\n\n"
                            ),
                            "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1,
                        },
                    ],
                    separators=(",", ":"),
                ),
            },
            {
                "arguments": '{"path": "shop/validation.py", "start_line": 1, "end_line": 60}',
                "call_id": "toolu_01UEHhHm6LaMz9FrziWGheSv",
                "name": "read_file",
                "type": "function_call",
                "id": "fc_toolu_01UEHhHm6LaMz9FrziWGheSv",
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
                "cache_write_tokens": 0,
                "image_tokens": None,
                "text_tokens": 4,
                "video_tokens": None,
            },
            "output_tokens": 321,
            "output_tokens_details": {"audio_tokens": None, "reasoning_tokens": 143, "text_tokens": 178},
            "total_tokens": 1198,
            "cost": 0.0130466,
            "speed": "standard",
        },
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": (
                        "I'll read the validation file first, shop/validation.py, focusing on the function aro"
                        "und line 18 with a range of roughly 1-60. The tests file could be read alongside it, "
                        "but since the user asked for validation first, I'll read only that one for now.\n\n"
                    ),
                    "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0,
                },
                {
                    "type": "thinking",
                    "thinking": (
                        "Next I'm reading shop/validation.py, where validate_quantity sits at line 18, to chec"
                        "k the imports, constants and helpers that affect zero, negative and non-integer quant"
                        "ities.\n\n"
                    ),
                    "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1,
                },
            ],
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
def test_responses_prompt_cache_hit_azure_ai(
    case: TranslationTestCase, gateway: Gateway, provider: SharedProvider
) -> None:
    assert_translation(case, gateway, provider)
