from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.messages.bases.azure_ai import (
    CLAUDE_FABLE_5_1_TEST_CASE,
    CLAUDE_FABLE_5_2_TEST_CASE,
    CLAUDE_HAIKU_5_5_TEST_CASE,
)
from integration.translation.runner import assert_translation
from pydantic import JsonValue

CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQS6gUKEAgSGAI4AUIIdGhpbmtpbmcSDLQu922okJauVttVBBoMAgcnYaXPP2pLp7kWIjBjWY/rKcIkRW/cK1zER1RvizqI4Z+33qxyJw9F"
    "e+n1/BHcFPZB/YEHmGpyettyI5QqhwUoNUlt00bsx60ekxYVjn/ocAkKHVywtpoVpn65SrGRBSzMIfVoEtecE/05Gzvy1GgO8L1995thSB+M"
    "E9+Lzc+bvIdirQ/jLWnlnE1L/Vg6/YtM4eUy8a4c8nd//zCPBxgHkZZDrvOKfFE2Md8eKPoB6Uh64DxV0qdcWpPqxdCviDEJzhARb0WMxOWt"
    "irKLLOTF+oc546ftUkF5xsbk+qN/96EVdjNwsYWr8OGv+OQdpEpJsT1ANkkverU2iFQ4oNJnW3ORn0uv6uccIRqFuyTFqXN4JefRGUvc8vtV"
    "iMdrUr3rIu6j/HCu9Lstm2+SVBnV1wWFzFi8HiIupfOebCGYb5LhvYlWR6UJPk8snpbw9/MfiCqLn+wW/pKvaTSQtuKvQUORftkyVeBmy0Mx"
    "UoeSiImk/CqbZ7u7t6wakbFXVZPc5zB1FJe9ymWVCACAFPayHJRLFU93wHjZ2ChPwYhG75HpiA3OordlF5usKP6orO95WU4h8w2FPuX0M2Zz"
    "K78MvESEUn/tcf0qthco+y9A1RCPF+NAdgagx3dDXNatT7/4W33yTdf/ZjFFS8UFKJ/vS83Ehp+OhUzVNB4g1g9134JqvUz040Mrctqnibt1"
    "+7YKm4nLOHuYxETr5JyHW/noo2X/aNVz8dbL64F6grNe/yofT/D2u7YuaiYnYCwmkQLCK5VmmwExUq43pklgYmgv3X2jaF2f4B6Ph84e3rDV"
    "1PQ9AvTgM3WKf0c57NtoMAg4K8NalHtPBELETqI0BnoZt6BW1ltm8ezQoiShdkr8Jy0SpjuaxQmaX9RsoLo1z6LfzaMAf5sXWQFHF8ata5t0"
    "bCzIKmeGV5j0+YHZ+wn4HAWu5XjrLhgB"
)

CLAUDE_HAIKU_5_5_CACHE_HIT_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011Cg37cRp2MtyQ7pW4fdgJX",
    "content": [
        {
            "type": "thinking",
            "thinking": "I'll read shop/validation.py, starting with a reasonable initial range to see its "
            "contents.\n\n",
            "signature": CLAUDE_HAIKU_5_5_CACHE_HIT_THINKING_SIGNATURE_0,
        },
        {
            "type": "tool_use",
            "id": "toolu_01P1gGqhK77Zpmcf2DrLYAUX",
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
        "output_tokens": 167,
        "output_tokens_details": {"thinking_tokens": 67},
        "service_tier": "standard",
        "inference_geo": "global",
    },
}

CLAUDE_HAIKU_5_5_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_HAIKU_5_5_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_HAIKU_5_5_TEST_CASE.mock_provider_response,
        **CLAUDE_HAIKU_5_5_CACHE_HIT_RESPONSE_FIELDS,
    },
    expected_litellm_response={
        **CLAUDE_HAIKU_5_5_TEST_CASE.expected_litellm_response,
        **CLAUDE_HAIKU_5_5_CACHE_HIT_RESPONSE_FIELDS,
    },
)

CLAUDE_FABLE_5_1_CACHE_HIT_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011Cg37VFyjKTzJLau9mXGWM",
    "content": [
        {
            "type": "text",
            "text": "I'll read the validation function along with its surrounding context, since the test "
            "file also matters but doesn't depend on what the validator says, so I'll fetch both "
            "in one go.",
        },
        {
            "type": "tool_use",
            "id": "toolu_01Dr7SroCW5TuKG8UrXY8vad",
            "name": "read_file",
            "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
            "caller": {"type": "direct"},
        },
        {
            "type": "tool_use",
            "id": "toolu_0161J4pCkkCDr4kTDeBdrLFE",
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
        "output_tokens": 248,
        "output_tokens_details": {"thinking_tokens": 0},
        "service_tier": "standard",
        "inference_geo": "not_available",
    },
}

CLAUDE_FABLE_5_1_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_FABLE_5_1_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_FABLE_5_1_TEST_CASE.mock_provider_response,
        **CLAUDE_FABLE_5_1_CACHE_HIT_RESPONSE_FIELDS,
    },
    expected_litellm_response={
        **CLAUDE_FABLE_5_1_TEST_CASE.expected_litellm_response,
        **CLAUDE_FABLE_5_1_CACHE_HIT_RESPONSE_FIELDS,
    },
)


CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0: Final = (
    "CAQS0AcKEAgUGAI4AUIIdGhpbmtpbmcSDIEmIhmjXKEDl9qQ+RoM3NMQ/MAzL69NwYvsIjBOfS+fszZRni8TH"
    "dv56E5sMXF1/rLTqxt4KLuUbEt3Ld7gIpTghpd7UUjkX8C/lrAq7QaeRYZ5Il6zb8/cKw0Gjcrw4wdDfBDVlE"
    "Jg5mxHCD3hAcKhr/GvvrunhApgYh2Xz5Kf47UnMLMLjT/wUngZ2X33mAe/tMttSi45ob5pXNcygGhatQAnvMK"
    "ehmDJe/K6Ps3y7EZXcNsdBlLnasj4ELYCiV3ZzhUcuqup3xIrUN16xJeDQZMl98J3FwMiyz/Y15/1A44oZoXa"
    "IqZbdRRQFKNyvTyhjbL981n2TKr22idY4fkXcU9MugK5GVR0ZRb6R9Q62YuCjP7Fi0NsI1PwHRwPy4B3hLNaQ"
    "5EtfCb+F2c+/3d0DBwMtq0QelPSqfMu91VvTGZYfnoCJHqvpXgRrS2a4+UQ4cS0B5UanP8wFpfPtHMQkM31Bl"
    "CNXdgu2SXjE4cu2A0cw1uOkTEYmc2bOxXcFFqpyEhM8bAMtxX/KBIRND/+NTsG2aOx7p62zAV0n8/dgiJCrbn"
    "KsOvDk9GiENmHekzPN8t7gm3j86uWesi+dUU3zaAQgIge9IyzZ9sjtid8ZOX+n7go5AGD/17lXbKRKgvlGvOk"
    "yJ671+qL7mCGLIf/TBn/y63M6mjoraImRPcwh/FOvQ2Xij6GT794oR7CToSJlsgP6iPUkE9wF/w01Zd/03omv"
    "v49ZWma9OlmN0i3EPFVyRd9s/2Ql3MTplVLXwrWMqw2D+HTvOP/P5YH+DiwIiOZaFoJ2FZcpDNoTcCc/8gDdu"
    "uvSuxqdlcjLB1jLjjUGGZ0QJWWDsjXiOMQ2NazxSyN+HkX5WtKww5AKmX6D1M1EO8rFyP2S4qMSZ9YD/MOoJs"
    "Jq/f1/fHyOwY8UeU59M9EhuCwiHH4ikLpqFknX5ENOeOWiOEsKed1KqRKRZM+9vB1L4KBTmVTzXSMZHX5GUmK"
    "sKd6frRpRnbFGTDvgtO7Lkpn38mE1eoBKirfO7M6tj48MYy08kwJkQURjdjQ9cPbcHwDW76WqSUHSKjVF8yNC"
    "UXtyzpuGoTt1bgfflpnjQIfiDG3MN5U9jv7r64Rj/nkMp8oXtPG7oUI5L4mLih7ZYtDk6uRmW/qVOT0yAzVAt"
    "ARkvnBNYdRrnu+eJYI+lDOvQHtQ0y7C1jQeO2LPQA5+jHYlN++/Ts1rqRi+LveBpal1McpyMtgAG9DsZN/D/s"
    "eXtuSo52lc7kwUUGqIzBad1Ay8Ii8FUBQGAE="
)

CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1: Final = (
    "CAQSiQcKEQgUGAI4AUIJbmFycmF0aW9uEgxj67ymz+s6pczFGcUaDIJJSum9cUnz8fQgBSIw7/rVm7Fh0ODW3"
    "szBUb969R0RgLP7IS75YMdNGlSrWzx2QaQgzmXhoMvNLvdkjkSUKqUGMFH03K8BHSXJ40jSZXK23IdkM7WE8S"
    "2iIArNlni0wrRGyvJkX34nd6f3EguKoDlqchZEjmjfhxW9vBPZ43BXX91IE+MfMvhCCJRo8X740+gaLoGNqVC"
    "VZ8qThUDdhOre8A52kTtO5+NGzaAKWrUA7XxBR9ohk5iRWiDYhsKONOlT2eNYvkYSzRoYjbYrH812n7u5mlQP"
    "uC92F1WkrSTIMdb/Kg1up4l3azCwVMebFFbHvi373X0/o0vXHxLJN/XLuy5tmQnfl3aGBQEwwlehVlwR2rhux"
    "kchGRpzm67JooQnEgV+YYpGgPR0JXCJ9s3VMc8OmpuScOufl99S8hTibwiYCH1d0CRbS/mziVIv9dMmMqy7Ja"
    "GzW/rTvlutRF/n/XpcPUCGQDwFYPzx/MUva8Gz1dN1vfMACi79nBVCHx/5+mPTovzc9exzrK7qdpW7kdbTcjw"
    "MZRsOk7dWrzN1isatFxzxr8492nUvBh++zB8RVXXKqDUFiG6Tn/LSZf7pytufZqO+GfbigIRPzKZT42rRkM7R"
    "Gwa2POjI2UT8kJoie2eS6cDs5vv+vE4tgHcHsmZtgT2ll8HkJ58ksXE12zcPvnofJUSvH8km0M3Qj3+AhuGVd"
    "jUJv/sYO1Wrmjv8GlyXZtQ6dUjVI11v3JLv6S8J1XYIP0fbTr3uqGiFYKtKR5XjgYeElTlWUhlQRFWTq7PiFL"
    "4hvCiqRfDWBPqzVZrpZjqMDGcQyLQGr2+zNp8ghxOh9Cr9vzXpDz9Z4PyphPa53IgiScsDnB4kf3ZD8mylWWi"
    "OnGV7LFTXt/Smd6nex7LxNHU9VMZ/CcBxwMqiE+gxHYvMDCJ/lvpAIbFVQ9vz/edSnKbVGyMCWET6k0yPB9L3"
    "j91GGjh8O+Qn40JYkK7lFfNZRCP30Pi5WpESkEa7feBPK1/yLPqQqxi3+sqIzSLTHHI6gAb4PGyVkpROttpVa"
    "D7qzGXKH/fRtpMivFdTRGskHJ/kVFKNS/dCLTrb0KD0dG+HOsHjOc+3eV5BXLVg8OCJl0xPfqVt5DQaClUwkL"
    "4ULkbCcwAixSK3RGeRk86QChgB"
)

CLAUDE_FABLE_5_2_CACHE_HIT_RESPONSE_FIELDS: Final[Mapping[str, JsonValue]] = {
    "id": "msg_011ChrMMH8VkkfmYoCkMtdjD",
    "content": [
        {
            "type": "thinking",
            "thinking": (
                "I'll read shop/validation.py first, starting with the function around line 18, so I'm"
                " reading lines 1 to 60. The user wants only that file read for now, so I'm not adding"
                " the test file in parallel.\n\n"
            ),
            "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_0,
        },
        {
            "type": "thinking",
            "thinking": (
                "I'm opening shop/validation.py to check how validate_quantity handles zero, negative "
                "and non-integer inputs, starting from the top of the file.\n\n"
            ),
            "signature": CLAUDE_FABLE_5_2_CACHE_HIT_THINKING_SIGNATURE_1,
        },
        {
            "type": "tool_use",
            "id": "toolu_01L1bx94FgZuEMD77LizQvoE",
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
        "output_tokens": 284,
        "output_tokens_details": {"thinking_tokens": 109},
        "service_tier": "standard",
        "inference_geo": "global",
        "speed": "standard",
    },
}

CLAUDE_FABLE_5_2_CACHE_HIT_TEST_CASE: Final = replace(
    CLAUDE_FABLE_5_2_TEST_CASE,
    scenario="prompt_cache_hit",
    mock_provider_response={
        **CLAUDE_FABLE_5_2_TEST_CASE.mock_provider_response,
        **CLAUDE_FABLE_5_2_CACHE_HIT_RESPONSE_FIELDS,
    },
    expected_litellm_response={
        **CLAUDE_FABLE_5_2_TEST_CASE.expected_litellm_response,
        **CLAUDE_FABLE_5_2_CACHE_HIT_RESPONSE_FIELDS,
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
def test_messages_prompt_cache_hit_azure_ai(
    case: TranslationTestCase, gateway: Gateway, provider: SharedProvider
) -> None:
    assert_translation(case, gateway, provider)
