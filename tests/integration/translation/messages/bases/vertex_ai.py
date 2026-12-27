from typing import Final

from integration.translation.case import TranslationTestCase
from integration.translation.messages.templates import MESSAGES_BRIDGE_RESPONSE, MESSAGES_REQUEST
from integration.translation.templates.vertex_ai import (
    VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
    VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
    VERTEX_AI_GEMINI_GENERATE_CONTENT_REQUEST,
    VERTEX_AI_GEMINI_GENERATE_CONTENT_RESPONSE,
)

GEMINI_3_5_FLASH_THOUGHT_SIGNATURE: Final = "AY89a1+kriNs9YsPegJQxgjTWsMlxsqPU/UkHDyz4EK+3FRrE52ygqPIHTvkblgKKiO5Fn8R9D3iu//i+YnuuZ+e7W0yxUoFScas89b5rn3vZHsihnUA7VTe3b7beth1IftteoTGZ3F8OSLrSIP8HKn4xTIx35eeNEt5oiD3K5rTQrdklqO277HvTDhu/LuZhZ0pzaWciGQEc61epIBBpC2ygu8V4L8TekUVZnz6qzSzxipdiQStQ8dZou43334hMnxOR6JjJCGxqt/1K+C0vXX6YP6f+Bph5VhPSnvy2Z1uApi3TUxAcsDDyVewIr+ha2G6DPhN1Oi5uZZNhmbvH01Uq5OOquF1uEICq2m/35LhJIbDNM9N7oI1Z6L94P9xdugeFXM2S7wdJfc8sdg09vEzNeA++GK25zRuB4hU7XyaG4XnWjmu2kswi4sf+EyrO/K0P2tb/ZCJu7kJTtWTiD1wgSIl1eqS8ORKKsXDN2hIbFrtsNR50WIvVzd6"
CLAUDE_HAIKU_5_5_MESSAGES_THINKING_SIGNATURE: Final = "CAQS4wYKEggSEAIYAjgBQgh0aGlua2luZxIMgzBnOw4aYVVqPKRPGgyphQhlJ0pt7tgasWIiMOWM4ATud/TWad7qo/Eh9ZSXhK3IcgnwdgqVeXog9D1q/y69qnyrHdN3a8RYUrAgtyr+BYkQvRW/cF0vH0l86vIM95N77usMXdZKRX3I8XW68KpQedYwFoR12sS9q7A24CcN5UMyQljcF76GhmAFnvpk4yEs7pk8b7ZRSXzBsU6wJfMYCoGXC9r3hZN8m4sBHLJGJRv5ekzEVGVvGCYooE1fBZ8ik/j2DCNOyVdDs4/7xzkqRo7dgFsNJI9Nm7+HgwEdvb1rORObJWooeYb8tfofTFVO43qvNdvM2p2d1Dcf6lsQmvE5fgDFc0t75AuvSZUrgDNe2bMXd2USxxL9YtJ1I9ae96hZAnyOqYZlyiuZf5lZtQQSRouVIdZvFUNonOHLy/Uyw/BGF2bO1/5rIFJBDJC8C6BpbyfDQPpal4YkALulDdgeJWI6dmJYUiK+A+3zcVgQh7at5JPbG5n0tQgO2IFkayqLjCf67AaGS6Xq8J97F+FSwppKvS0TvRbTEvIK1iO3HZZRwcRIcFBn5Llvv6R9JFknXEtohUqvfTnZfuPQ104vxqm91G2rFK1R6C1md6Ze3pJWD0wgkgZyQ7PIKsAmBF1qNoniFi5GVRJx6XHSzr4ZAPDDO1aYABIRl5OWilrkQP3xedj5pcAjJqFuto3cXlhQSNUrocOpEV5IIXxSJc5g5VwYAybpMU4FVImzkCJGJaHLWQKRo0k4IcvXLxBPNXZhop2CkEeazZskF4de0jn1dJa3sQ9rT+7fNVEWPvP+lkBqu/lfObBPVh5jGeouDrRcJvyeYKNZ0NQBdznM5rv4rN8HczeYg1WaYuNOMBvkqT5Zg/UhLHhHV7NWBSa0zt9DPevU/S3OBR1E0YIzCtPFTa0Ia4gGTX40hEc+supCA3h4HpehqMqETGe++Ah+U10HRhlb6lVfRhkU0ypdPqtpodgw/OdUOy7f3/sc31xknudQMoEQqv48F4gR34ee18Op+w1MGn0FAzAFE95D2BuJObRqUhZ6N6nWtlWOqJjCPR+0OrwR3JlxWh19Vxps/ASL6HaJKjClVG2ffojvmVnY8aHjEfI8ifbHE6EYAQ=="

CLAUDE_HAIKU_4_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "vertex_ai/claude-haiku-4-5@20251001",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-haiku-4-5@20251001:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "anthropic_version": "vertex-2023-10-16",
    },
    mock_provider_response={
        "model": "claude-haiku-4-5-20251001",
        "id": "msg_vrtx_011CfjuyLkoJCtCANzSshqj7",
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
        },
    },
    expected_litellm_status_code=200,
    expected_litellm_response={
        "model": "vertex_ai/claude-haiku-4-5@20251001",
        "id": "msg_vrtx_011CfjuyLkoJCtCANzSshqj7",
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
        },
    },
)

CLAUDE_SONNET_4_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "vertex_ai/claude-sonnet-4-6@default",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-sonnet-4-6@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "anthropic_version": "vertex-2023-10-16",
    },
    mock_provider_response={
        "model": "claude-sonnet-4-6",
        "id": "msg_vrtx_011CfjuxNMG2o9mmi6TvgC48",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 18,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 5,
        },
    },
    expected_litellm_status_code=200,
    expected_litellm_response={
        "model": "vertex_ai/claude-sonnet-4-6@default",
        "id": "msg_vrtx_011CfjuxNMG2o9mmi6TvgC48",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "container": None,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": {
            "input_tokens": 18,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 5,
        },
    },
)

CLAUDE_SONNET_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "vertex_ai/claude-sonnet-5@default",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-sonnet-5@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "anthropic_version": "vertex-2023-10-16",
    },
    mock_provider_response={
        "model": "claude-sonnet-5",
        "id": "msg_vrtx_011CfjuyZQJsY8CfdZxY6C9E",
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
        },
    },
    expected_litellm_status_code=200,
    expected_litellm_response={
        "model": "vertex_ai/claude-sonnet-5@default",
        "id": "msg_vrtx_011CfjuyZQJsY8CfdZxY6C9E",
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
        },
    },
)

CLAUDE_OPUS_4_8_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "vertex_ai/claude-opus-4-8@default",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-opus-4-8@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 64,
        "stream": False,
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "anthropic_version": "vertex-2023-10-16",
    },
    mock_provider_response={
        "model": "claude-opus-4-8",
        "id": "msg_vrtx_011Cfjuyk5joSiAW8h6nktJh",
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
        },
    },
    expected_litellm_status_code=200,
    expected_litellm_response={
        "model": "vertex_ai/claude-opus-4-8@default",
        "id": "msg_vrtx_011Cfjuyk5joSiAW8h6nktJh",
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
        },
    },
)

GEMINI_3_5_FLASH_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "vertex_ai/gemini-3.5-flash",
        "max_tokens": 1024,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/google/models/gemini-3.5-flash:generateContent",
    expected_provider_headers={"content-type": "application/json", "authorization": "Bearer scripted-token"},
    expected_provider_request={
        "contents": [{"role": "user", "parts": [{"text": "Say hello."}]}],
        "system_instruction": {"parts": [{"text": "You are a terse assistant."}]},
        "generationConfig": {"max_output_tokens": 1024},
    },
    mock_provider_response={
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Hello.", "thoughtSignature": GEMINI_3_5_FLASH_THOUGHT_SIGNATURE}],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 9,
            "candidatesTokenCount": 2,
            "totalTokenCount": 95,
            "trafficType": "ON_DEMAND",
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9}],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 2}],
            "thoughtsTokenCount": 84,
        },
        "modelVersion": "gemini-3.5-flash",
        "createTime": "2026-10-05T22:54:50.809002Z",
        "responseId": "uirEaqqwMc-U9LsPjJTYuQU",
    },
    expected_litellm_status_code=200,
    expected_litellm_response={
        "id": "uirEaqqwMc-U9LsPjJTYuQU",
        "type": "message",
        "role": "assistant",
        "model": "vertex_ai/gemini-3.5-flash",
        "stop_sequence": None,
        "usage": {"input_tokens": 9, "output_tokens": 86},
        "content": [{"type": "text", "text": "Hello."}],
        "stop_reason": "end_turn",
        "stop_details": None,
    },
)

CLAUDE_SONNET_5_5_MESSAGES_THINKING_SIGNATURE_0: Final = (
    "CAQSiQYKEggSEAIYAjgBQgh0aGlua2luZxIMgrCyOX5aamkI52eqGgy+6kkncswGkygvTJMiMP0m0811aMrw7nEXG8RULCLVjlRy"
    "YnR1NVQMPi4D8+0wd7GpOQ3kYb6rRHr4eZQrXiqkBeZyXjb/2wJIq+K8HxoIHFJ1u6xQrkMnZ/tA6M7Kt9Hvftp9EvdEDGYlEN9t"
    "aLY0iXPBS0XwePUByV3ZDxTgNx2wXj1K88BwXtpQYYdDUFFb0pC5/HlxxZE1xHeQpHX/7sfTroWGNNco1JKKMC9FfT/YkHM+CaE+"
    "LnIaPmL2Ft5t/4UhwBcgIbGIrj0INS0QObLNVSy32zLbxiyaDzC/ZVb9FC+mzRsQdkUpKDsiZMc0quyLrmuCl0cxuypCFiwPXrTM"
    "mRSMZiHN6LG/D0w9ySgHalASqB11GuAKPq34XXfK/+xbgwpGnBSKqFYn5CZkVzjV9sRdNMxRd+NjL/RN6DbyFm3xDF9VapDqjkuc"
    "MQUUJbHRDP7nIVRPGvSqE1cE2qhrimR8uKKH9MtjMG6EPAaL3gMWyIwpxM7UOX602XYgpQpxNa2yGdtv2R8740FrKRucYsKkCRbo"
    "fO7SI8p+mR8KChm0zY6Q+qFWsZvaeQZPrxvERghOKvXDBwbCtR2OIru2ru6JeBfNqJZsIsPGBBENEjI0LkB/D9/iURQaqO1wgXLb"
    "HWtSt1ErxTtGRjWEKCEETfy77eoWptmgGzitX8Qoim25TVjTK2Pig7rWfapiOrxpLFo5zGfDuKJuVqDdcS77BXQ+LpfzaD0AWoOx"
    "z3VCLyX0wgttyDDuAF423Iu6HESf0z6FbPpZNiuJaAARNZAFYhp0AFHCCwyRtGqUuas75Jzp2bpCWzlpzJVXZ9vbWS+AYkBEwaig"
    "MuGS6q5bz5efcypwiv2+OHPGOh7Wj73BgGyiwNg8KLGIR/xWEkGuNRPrApty7ABzOlZNIK9Ti1Ay2yCBIZWQSAfTPmUBcZi5xlgB"
    "LmA+bljzJJq/cJ4P7wec/5WeHyYVEwQ5pCOcS3mRj5QYAQ=="
)

CLAUDE_SONNET_5_5_MESSAGES_THINKING_SIGNATURE_1: Final = (
    "CAQS3QUKEwgSEAIYAjgBQgluYXJyYXRpb24SDBELWnnn6q16EbJTkBoM4dA0bbJp1Z9s2epTIjALivb2lWtreb6CmIP6jl8Af48M"
    "XpiMfs5leblsmVBauYg0j+JPBYYDD92ttpEDBiwq9wSfdfC1d1MhZgmJ+dB/DAUva2swtVmdUIpxDfPT2jXA1v/zydQ+GUGGwfGX"
    "FoaACIyUPYGR1nmtfrxp19wWKJkFFkw/NM+pjmK+yTLlExT3ptqwPmmCTC5q8Zh6GjWnKi0OXVdo2fkb/4OhkX8Xpib1TLL8iwD8"
    "7+jwqNbbNMIE+V5Pf96dI0yCkFFWNmtMf538o3rfsk1lvD7J1XR2ISOur0P0osPbG0huA/2oZrgLw5ZEWI+myvStm7JTnP31Jc+N"
    "0JJQDhhTZOaWqxPmzr2AB83eaLSWqpgBnuPnpzgMP0Q3qkQjGmGFO35FkvN0QiTDgsQXxqVT+seLM5KJ17h+H2+Gj16atqfD2cD9"
    "WzDrEAPxD48srrtbtcIrWkz9PuaezfqRanwj1HZWL8CKDPxkvASw3v2vwHYfCZ772KckH/xElpoa4HSLt8/MJqpNklxEDV6MIQgM"
    "y0gkfq4NlqRff2+yUsLEQdEQowX6EjFhjcvDZEJSHGoA5cNWBl0rL7GIoFOlDtqLo6yU9JzKQrhVmaST9xKSqTbQ2UlMTZaAWc51"
    "dEyf5APmS+o/xcwnMa3T4l1NWhtZgVCBv9L2Eq7FxP+VNeaIaaY+GJw0EtKo5zEsik39uBbFhzCIIMZfcjN+EAFXy0y6/AUiQjlj"
    "BSiI14q3AIhGxn9zMuPiPTMdbL+UNHNSTDOccJZJAR6P07T+5TSFtnXQhau7nooQr1cirtLYixb8KeYZRTqq4CAUXdI5gfq6P6jt"
    "3oJm5yqmTJ/gKn46uv3mtWMVKnKmflfLT8bmYcm5ZVtyN+T6g9zwraZpdmA11u/GszOiJkglV1Vr3MyTA9CNGAE="
)

CLAUDE_OPUS_5_5_MESSAGES_THINKING_SIGNATURE_0: Final = (
    "CAQSuAUKEggSEAIYAjgBQgh0aGlua2luZxIMuvOumb0X7WEvCG/pGgyEiubGiCWEMWg7YgQiMOhK4Mj8OKMMZOczi5roOTadgSLN"
    "L6MOk46J66LvPfihwIwowsxxkYa+EszhqUBYXSrTBIe+i63dRgUJd70m96/EnLB3GHAq+Q0ZhpE/USuwpJTc+MvI7KpuGtExRfnk"
    "OXzocJOw+R6FxqDO2dHHp00t9+I1gKCFUTqrSfKO0YZspMYfJGzSRjx5vx1equok7iV0k0CoQ8kMpRLhD1zTvf862EX8GpMcNkQs"
    "unrK/y7sQAhjPEDtSW4V8ipJF6E6RfJv5YOEsQKVx1kugmQEmItq4TLSMZd06Cip5CIkYrSsGhLYBfv5S2PFjXQGSOSkG9MDqjbI"
    "kPzA/1H38oIpdRjvQYMnrfAo+SaXuXybcUM36Svtj/+KCfG0A7Qb+Xhs2fT322lCpneyN1hXpqu6C0xGipHn2UDmIKxXcuOcet6J"
    "cCsjUB5BGf1H28hTtqZxunXUpZ9amTkDnyiXEEd7cwcdvFaqVd3/vRPJMSHLwbL8zY0VkWProBV54vW8GgPCFVWFw9B6LxjoPpbn"
    "7DiDlPPpQMik03iC3z2K3HPunID3Zx5LQ80nhueu0pec6rmWKijzQy/KVP5YRd8e2w2WpEqi8OwbJzFqUC7Eb8YIpjSs629/vhW2"
    "xJt09F0z2sbrs6JS8XZf0zzxWWLjoToWw/YKoJ/GOnJKxWJNI/4FutZ2Z79Xtdtk40DVQbjD4HT6MTw4r2z2UbnwkvACfUhqc5yE"
    "kH4lsmx5tSzh1kLfJEAmqwYrHDwYCvT3AUrl9f0EMPQiZpE0yPu1A52y4Ko/6uQWGHddGqtG96kLqb8BhPQR4p+XapjW/6MW6gmn"
    "kqrPPK6cl3CzcCy83Qojr1P3tt4CHu+bOeIYAQ=="
)

GEMINI_3_8_FLASH_MESSAGES_THOUGHT_SIGNATURE_0: Final = (
    "AY89a1++F/LsezPdJfrsXn9QhCwRsfuV/aT9QBFOa7bhIIgH0w67lP4bEkQBbUUZZ0V8XvQ3oFv8ZHuqJkVSGzArEgbhB2T5eu1o"
    "2zdg49SAfe/ys8JU77vwHhY630gFJq9fMFA4Eq60R97uaHZlDS2xp0chq32FIHizcI8fRVpRQf9i77gtdZ2UTaQ27C4ak0XzAsF8"
    "eYK5XWPD9mfJUj3qxwl0jJ3jVRo9ooqVHdkcRI6HXFazfuyDex3e/jd7AB9aeEQ7Ju4a1805jcm6UL7IUv1CPeGTuKnW5g/jFMho"
    "I5V8Zx2wLmP/IJimlPPvgwtyZ7CqnEEgiViLUUQoBZ9e2RlFP6SyfNs8QsyN+VjGklMM9mTZAGwVPbX2JofYNLoOXVpPQgEmH+lh"
    "PjomUTbYyuSMTrWZLBv+QpDAOs/oQaUP0SEX2V9aJHNqB/wLDN/4WygO0Aj3WRmXmJLOiwj8vl2asqtDNW4A2oePoZI4sI2Fh4uz"
    "6R/RqBfl4tTKEkAKs+3Eo3geZKaey8bNht+8abaudshgOhbNH9ON7YwM/S18LAcUXmcDWi3L6URw2BpJ/hmUIddsFeSNDJyW9sPj"
    "xGmLwMENxL2ETb/EsEnzgFfNMXmdE8JA7eWvFtc8E/TF1qO8+Z/nA9fOi3wtExL0i8TTfIuGPNaYvzS42c+9ZBtIRUa5UqFeJwXa"
    "NfHBKXZV+bsIvCLYFGHiaKReTP13KlgU2/pXCH608xM9t5F8Jqs3RSHnK3p4aDCH+9XS0pZd6j+FSiGSlDRf5xCPBV6S8ZE53547"
    "z7GWYJBeOGl61q/eEnMZ0PcGczGocHVLaIH0tNtlmSlploCdgdOCbiKH/k4ozDq8+XLhxS/LOfwOS+a6YwoZzEEsxXjwVy05h+qZ"
    "QtPU3EirPC38+Hky2bY7ZWh1Kp2PMBECnclLvTlN82rWAxfKV7693pLIAx7cyNy3aC5fU2aR0ByyB215evU8jpoe6LAnBKWdnRab"
    "vf4tvp6mZofYzFI+GWlCR/ZvH7rduHhm8L79EP0l6jgXSvkOX+kTcMj4gXB2Ty4SEZB8GfuMBhQeRrnIw5GZXl6llMrdF2fBshv5"
    "lEE/xJUvYZVCO6KiUXDz8eSoe3IpxbMPoL7zP0HEaz9jEKIo2zicb9tc2rNptkpBO8lq3XGsgsRS0OaF2HQhyDjmhfAeO3rv1o1o"
    "MwcHPRRL74cd8NhgT8u8Ub00tYb8u1xcgXRDcMKY/09/QMxvf0Fbp5wrAf2Mklc5ZGd1dqsPR45iFuI7Oq3yLsufEZ8Y51R0pe+p"
    "WjUskLdSMnbVdWhAzSevKY/0MQUhgx5BGkuguWWwsVrllJ+kGus++eDy4ti4Aowlc78brDFJ2S3ooC2h0OBh86w7725JPe/FL+q8"
    "ZkbGLlIwqr6YLEqb+xXsBO9ffwbg5LisXLD1+ZNtcEaecrEi2vcRVCKur5Kp0Wk="
)

GEMINI_3_1_PRO_PREVIEW_MESSAGES_THOUGHT_SIGNATURE_0: Final = (
    "AY89a1+Kk+qLPv2hT8v72PWRRnf/jCTgUnIw5y2JAFmJUzzsseqTRQA/L/XoGa+l56wDzylZtjpWPupaluVI2ih517CV2zWrLqCU"
    "JM/82tw2mp7qOvywPkjUuZL9Pe5qVnCFjQZYbZQIByZY0z75bq71b2gJigTfOQhsD/0LkvZUDUeyyihh1v/uhT33aUVwLCtXrJ1b"
    "vkWS8CG204JzwgFKAXzYoNV99iro/PN7REisc0rc3osleu93uRExX028ahy9vCvzXh8XFfgjMBTj+5O0clsl5EsF2wSnRiB3llfh"
    "ETYs+5v6VMHpYPXpg9M0T/S0UltgN8jDUxKVrroot7bjDHGDA1przgemEk4iJ/kkf3ZgEQS79Hyn/cF6OLnXuQikr3Mo3qYMS+S+"
    "sm9E62/xoPCuzP7vUAg8uzYzpNmqKECV+mx7bIb2jRe8fYEsE0ctZ1sc4mxjsXqLKFz/ZqGDraRpxVAp9YXNk4CVtNW7HsvF2yUC"
    "7E0Z68mR0AvUuIAizHHAasYgOAGVDYJrwTvR2cr7HQcxz1JoHWe9N09y1AOJI8qnaESryZo1NWatTgb/4ei32Zp4eB71u0S8Xq/I"
    "bRPfreLSDZe+UhNM0Qy2vscUZd6iR1NO0JY03GWxJFzSdjDJi2s3qJEIgtlWNayUIl1NbIzTDlCV2Ar1e5b9U4nJLvRb2g9dJPGP"
    "eFiNg6/wLaaNvgtxXqJNoYR8gFB2rY5NHBm23Po00vPsnb3qW7AEkOTSTc+3W5krqAsIWLYo+A17hs+kHaj1Q5kuQ0JAdZQHSLYe"
    "SJMvfMR/Cq06i+2sfXVbJYBnDqLrNXTBKY7zlat2S/Ku32s1qyi2dDnNxKNFbE7/z5xPJNSQE+icVG8dKKXKi9k9H5utqJQPuDc/"
    "mHYWCccrrEZa1A18E5TVVLpBlCeHILz80FB50WbJ8FZP2kUAzR1XlMWI/N6Td4+n1Ewl7kNneT9cBXtEoXZHyjNOCjEeKrZjB8C4"
    "LK6Ck6NmG4+1InP7dlVxiZ1uVKnnp7U2eXGNS4zU6fZ1wQbG37cAiqbXj/76f6ez4/w="
)

GEMINI_4_ARGON_MESSAGES_THOUGHT_SIGNATURE_0: Final = (
    "AY89a1/RSn20UE3dvcqrPsNoEs739i6LfLmFV/lDmMH140T7bWArO7hY0MDQce+DRbIBGU+d1ZkqSakUkfHGg2OQ3gNRavTI64N4"
    "7kw/3NpbO57RZq7o8VfnE4AqsFw+LnquTYD1JO+kT68ovHJXc+drutL5R32m5o0wu0gCxq2zAlc4qjiXWKWF+HTzaCGqx7xRygUD"
    "DPiPAodLqLhTNFNSSPs1zNDHALznl6CNHOZa2gNv8yN66BWn9+wHbt7WuEpACcQGJpfMjqHBoDDb0alSRNgO6r3+m1yIKQ+isZIJ"
    "MMybfP6dV2erAKPuoYC+YJHgAK0vi7K9aMJwySFB9syBoF2s6iBg20fZXomBn+iF1/W+vEw+Tf3wJ//WK9qnKkNkKk9OeKk3bN2B"
    "D7jEahual5cQzx5RPiDxB5DLPfxr5J+XZvXP3ZmB9V272LBT8sIPdmuc2kMt/1drXirh+z6ia8V/ePmOKcgyCBKSogFMWGFTydBh"
    "1sNz79aWiofiXlC0JSovAveQ+46nDm7D3bXPA2w0umz/ac9v/95suuGDq4ijo840DqqLLGXUu/ZSyUb++LqvSkg5YYdvc6sQQmPd"
    "ztygGH0dC6udIKvCuOYo+0ctUN/9HGSUUvjTBYT0kv7gXtrqe8cV7MPasGKHWYpaHspVu0k0qXQo4PdINS4lnetIIT+lV9L6sxvk"
    "KVpmjeE3ktitlE3GyjhyznzcB0DCNpGlWf13GXBokyv4OMtr6I+jYtE2TZRsSTBv6wEmNwnB50yWvBPSph86Qz5Yf4S68KQBEbwH"
    "bssQoZ3DgoG2sk+ybNbAEsBLCU+35/8iMk87/dngk7mbM+EaVaboyGBm9KXzh8Kk"
)


CLAUDE_SONNET_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/claude-sonnet-5-5@default"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-sonnet-5-5@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        **VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
        "messages": MESSAGES_REQUEST["messages"],
        "stream": False,
        "system": [
            {
                "type": "text",
                "text": (
                    "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. "
                    "Explain which file you need next, then call a read-only tool. Never change files. Use the messages "
                    "client for this project review. Consider zero, negative and non-integer quantities before choosing "
                    "the next file to inspect."
                ),
            },
        ],
        "tools": MESSAGES_REQUEST["tools"],
    },
    mock_provider_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-5",
        "id": "msg_vrtx_011Cg38paXLscBt8ARDQWjmd",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "Since the user asked for the validation file first, I'll focus there rather than reading tests in "
                    "parallel. I'll pull a range around line 18, say lines 1-60, to get enough context.\n\n"
                ),
                "signature": CLAUDE_SONNET_5_5_MESSAGES_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": (
                    "Next I'll check `shop/validation.py` to see how `validate_quantity` handles zero, negative, and "
                    "non-integer values, starting from the top of the file around line 18.\n\n"
                ),
                "signature": CLAUDE_SONNET_5_5_MESSAGES_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01UHVgrFsbouYKZ8mjVaM2wj",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 257,
            "output_tokens_details": {"thinking_tokens": 159},
        },
    },
    expected_litellm_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "vertex_ai/claude-sonnet-5-5@default",
        "id": "msg_vrtx_011Cg38paXLscBt8ARDQWjmd",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "Since the user asked for the validation file first, I'll focus there rather than reading tests in "
                    "parallel. I'll pull a range around line 18, say lines 1-60, to get enough context.\n\n"
                ),
                "signature": CLAUDE_SONNET_5_5_MESSAGES_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": (
                    "Next I'll check `shop/validation.py` to see how `validate_quantity` handles zero, negative, and "
                    "non-integer values, starting from the top of the file around line 18.\n\n"
                ),
                "signature": CLAUDE_SONNET_5_5_MESSAGES_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01UHVgrFsbouYKZ8mjVaM2wj",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 257,
            "output_tokens_details": {"thinking_tokens": 159},
        },
    },
)


CLAUDE_HAIKU_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/claude-haiku-5-5@default"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-haiku-5-5@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        **VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
        "messages": MESSAGES_REQUEST["messages"],
        "stream": False,
        "system": [
            {
                "type": "text",
                "text": (
                    "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. "
                    "Explain which file you need next, then call a read-only tool. Never change files. Use the messages "
                    "client for this project review. Consider zero, negative and non-integer quantities before choosing "
                    "the next file to inspect."
                ),
            },
        ],
        "tools": MESSAGES_REQUEST["tools"],
    },
    mock_provider_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-haiku-5-5",
        "id": "msg_vrtx_011Cg8BfjWDUi4ZYQxpy6aVM",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "I found validate_quantity defined around line 18, so I'll read the validation.py file from the start "
                    "through roughly line 60 to capture the full context, keeping in mind I'll need to check how it handles "
                    "zero, negative, and non-integer cases.\n\n"
                ),
                "signature": CLAUDE_HAIKU_5_5_MESSAGES_THINKING_SIGNATURE,
            },
            {
                "type": "text",
                "text": (
                    "I'll read `shop/validation.py` first. The search put `validate_quantity` at line 18, so I'll start "
                    "there and include the lines around it to see how zero, negative, and non-integer values are handled."
                ),
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01YSY1kAV4ayCLVdBJkSv4dt",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 292,
            "output_tokens_details": {"thinking_tokens": 129},
        },
    },
    expected_litellm_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "vertex_ai/claude-haiku-5-5@default",
        "id": "msg_vrtx_011Cg8BfjWDUi4ZYQxpy6aVM",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "I found validate_quantity defined around line 18, so I'll read the validation.py file from the start "
                    "through roughly line 60 to capture the full context, keeping in mind I'll need to check how it handles "
                    "zero, negative, and non-integer cases.\n\n"
                ),
                "signature": CLAUDE_HAIKU_5_5_MESSAGES_THINKING_SIGNATURE,
            },
            {
                "type": "text",
                "text": (
                    "I'll read `shop/validation.py` first. The search put `validate_quantity` at line 18, so I'll start "
                    "there and include the lines around it to see how zero, negative, and non-integer values are handled."
                ),
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01YSY1kAV4ayCLVdBJkSv4dt",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 292,
            "output_tokens_details": {"thinking_tokens": 129},
        },
    },
)


CLAUDE_OPUS_5_5_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/claude-opus-5-5@default"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-opus-5-5@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        **VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
        "messages": MESSAGES_REQUEST["messages"],
        "stream": False,
        "system": [
            {
                "type": "text",
                "text": (
                    "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. "
                    "Explain which file you need next, then call a read-only tool. Never change files. Use the messages "
                    "client for this project review. Consider zero, negative and non-integer quantities before choosing "
                    "the next file to inspect."
                ),
            },
        ],
        "tools": MESSAGES_REQUEST["tools"],
    },
    mock_provider_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-5",
        "id": "msg_vrtx_011Cg38pLy1pX8GQEfjq6NFo",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    'Since the user said "first," I\'ll focus on reading the validation file around line 18 before moving '
                    "on to the test file.\n\n"
                ),
                "signature": CLAUDE_OPUS_5_5_MESSAGES_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": (
                    "I'll start with `shop/validation.py`. `validate_quantity` is defined at line 18, so I'll read the "
                    "lines around it. That should show how zero, negative and non-integer quantities are handled."
                ),
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_018jLLjmUz5DQCg8xZ76kMFY",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 50},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 233,
            "output_tokens_details": {"thinking_tokens": 70},
        },
    },
    expected_litellm_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "vertex_ai/claude-opus-5-5@default",
        "id": "msg_vrtx_011Cg38pLy1pX8GQEfjq6NFo",
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    'Since the user said "first," I\'ll focus on reading the validation file around line 18 before moving '
                    "on to the test file.\n\n"
                ),
                "signature": CLAUDE_OPUS_5_5_MESSAGES_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": (
                    "I'll start with `shop/validation.py`. `validate_quantity` is defined at line 18, so I'll read the "
                    "lines around it. That should show how zero, negative and non-integer quantities are handled."
                ),
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_018jLLjmUz5DQCg8xZ76kMFY",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 50},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 233,
            "output_tokens_details": {"thinking_tokens": 70},
        },
    },
)


CLAUDE_FABLE_5_1_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/claude-fable-5-1@default"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-fable-5-1@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        **VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
        "messages": MESSAGES_REQUEST["messages"],
        "stream": False,
        "system": [
            {
                "type": "text",
                "text": (
                    "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. "
                    "Explain which file you need next, then call a read-only tool. Never change files. Use the messages "
                    "client for this project review. Consider zero, negative and non-integer quantities before choosing "
                    "the next file to inspect."
                ),
            },
        ],
        "tools": MESSAGES_REQUEST["tools"],
    },
    mock_provider_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-1",
        "id": "msg_vrtx_011Cg38pBu4rsBNuTwSrvoze",
        "content": [
            {
                "type": "text",
                "text": "I'll read the validation function to see how zero, negative, and non-integer quantities are handled.",
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01SNoqWEthDpRET4kp9iGsXB",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 129,
            "output_tokens_details": {"thinking_tokens": 0},
        },
    },
    expected_litellm_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "vertex_ai/claude-fable-5-1@default",
        "id": "msg_vrtx_011Cg38pBu4rsBNuTwSrvoze",
        "content": [
            {
                "type": "text",
                "text": "I'll read the validation function to see how zero, negative, and non-integer quantities are handled.",
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01SNoqWEthDpRET4kp9iGsXB",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 40},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 129,
            "output_tokens_details": {"thinking_tokens": 0},
        },
    },
)


GEMINI_3_8_FLASH_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/gemini-3.8-flash"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/google/models/gemini-3.8-flash:generateContent",
    expected_provider_headers={"content-type": "application/json", "authorization": "Bearer scripted-token"},
    expected_provider_request={
        **VERTEX_AI_GEMINI_GENERATE_CONTENT_REQUEST,
        "system_instruction": {
            "parts": [
                {
                    "text": (
                        "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. "
                        "Explain which file you need next, then call a read-only tool. Never change files. Use the messages "
                        "client for this project review. Consider zero, negative and non-integer quantities before choosing "
                        "the next file to inspect."
                    ),
                },
            ],
        },
    },
    mock_provider_response={
        **VERTEX_AI_GEMINI_GENERATE_CONTENT_RESPONSE,
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": (
                                "**My Thought Process on Reviewing Quantity Validation**\n\nMy primary objective is to understand how "
                                "the system handles zero, negative, and non-integer quantities, as this is crucial for ensuring the "
                                "integrity of our synthetic Python project. The user's initial request directly guides me to the "
                                '"validation file first so we can understand how zero and negative quantities are handled."\n\nIn '
                                "alignment with my system instructions, I must first identify the next relevant file, explain why "
                                "I'm choosing it, and then use a read-only tool to inspect it. I also need to explicitly keep in "
                                "mind the nuances of zero, negative, and non-integer quantities as I proceed.\n\nTherefore, the "
                                "immediate next step is to examine the validation logic. Based on this, I've deduced that "
                                "`shop/validation.py` is the file I need to inspect. This file is likely to contain the core logic "
                                "for validating quantities, and I anticipate it will provide the answers regarding how these "
                                "specific edge cases (zero, negative, and non-integer values) are managed.\n\nTo get a comprehensive "
                                "view of this validation mechanism, I will focus on the initial section of the file, particularly "
                                "around the function `validate_quantity(quantity)`, which I recall is located at line 18. I'll "
                                "request to read lines 1 through 40 to get a good understanding of the surrounding context and the "
                                "validation function itself.\n\n"
                            ),
                            "thought": True,
                        },
                        {
                            "text": (
                                "I need to read `shop/validation.py` next to see how `validate_quantity` validates incoming quantity "
                                "values, including checks for zero, negative, and non-integer quantities."
                            ),
                        },
                        {
                            "functionCall": {
                                "name": "read_file",
                                "args": {"end_line": 40, "path": "shop/validation.py", "start_line": 1},
                                "id": "call_190093",
                            },
                            "thoughtSignature": GEMINI_3_8_FLASH_MESSAGES_THOUGHT_SIGNATURE_0,
                        },
                    ],
                },
                "finishReason": "STOP",
            },
        ],
        "usageMetadata": {
            "promptTokenCount": 242,
            "candidatesTokenCount": 71,
            "totalTokenCount": 556,
            "trafficType": "ON_DEMAND",
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 242}],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 71}],
            "thoughtsTokenCount": 243,
        },
        "modelVersion": "gemini-3.8-flash",
        "createTime": "2026-10-15T01:13:45.750641Z",
        "responseId": "ySjQarHoLb2apucPwee_YQ",
    },
    expected_litellm_response={
        **MESSAGES_BRIDGE_RESPONSE,
        "id": "ySjQarHoLb2apucPwee_YQ",
        "model": "vertex_ai/gemini-3.8-flash",
        "usage": {"input_tokens": 242, "output_tokens": 314},
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "**My Thought Process on Reviewing Quantity Validation**\n\nMy primary objective is to understand how "
                    "the system handles zero, negative, and non-integer quantities, as this is crucial for ensuring the "
                    "integrity of our synthetic Python project. The user's initial request directly guides me to the "
                    '"validation file first so we can understand how zero and negative quantities are handled."\n\nIn '
                    "alignment with my system instructions, I must first identify the next relevant file, explain why "
                    "I'm choosing it, and then use a read-only tool to inspect it. I also need to explicitly keep in "
                    "mind the nuances of zero, negative, and non-integer quantities as I proceed.\n\nTherefore, the "
                    "immediate next step is to examine the validation logic. Based on this, I've deduced that "
                    "`shop/validation.py` is the file I need to inspect. This file is likely to contain the core logic "
                    "for validating quantities, and I anticipate it will provide the answers regarding how these "
                    "specific edge cases (zero, negative, and non-integer values) are managed.\n\nTo get a comprehensive "
                    "view of this validation mechanism, I will focus on the initial section of the file, particularly "
                    "around the function `validate_quantity(quantity)`, which I recall is located at line 18. I'll "
                    "request to read lines 1 through 40 to get a good understanding of the surrounding context and the "
                    "validation function itself.\n\n"
                ),
                "signature": "",
            },
            {
                "type": "text",
                "text": (
                    "I need to read `shop/validation.py` next to see how `validate_quantity` validates incoming quantity "
                    "values, including checks for zero, negative, and non-integer quantities."
                ),
            },
            {
                "type": "tool_use",
                "id": "call_190093",
                "name": "read_file",
                "input": {"end_line": 40, "path": "shop/validation.py", "start_line": 1},
                "provider_specific_fields": {"signature": GEMINI_3_8_FLASH_MESSAGES_THOUGHT_SIGNATURE_0},
            },
        ],
    },
)


GEMINI_3_1_PRO_PREVIEW_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/gemini-3.1-pro-preview"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/google/models/gemini-3.1-pro-preview:generateContent",
    expected_provider_headers={"content-type": "application/json", "authorization": "Bearer scripted-token"},
    expected_provider_request={
        **VERTEX_AI_GEMINI_GENERATE_CONTENT_REQUEST,
        "system_instruction": {
            "parts": [
                {
                    "text": (
                        "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. "
                        "Explain which file you need next, then call a read-only tool. Never change files. Use the messages "
                        "client for this project review. Consider zero, negative and non-integer quantities before choosing "
                        "the next file to inspect."
                    ),
                },
            ],
        },
    },
    mock_provider_response={
        **VERTEX_AI_GEMINI_GENERATE_CONTENT_RESPONSE,
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": (
                                "**My Thought Process on Quantities in the Shop Module**\n\nMy immediate goal here is to gain a "
                                "precise understanding of how the `shop` module, specifically within its `validation.py` file, "
                                "handles the input of item quantities, with a particular focus on zero and negative values. This is "
                                "a critical area for ensuring data integrity and preventing potential issues downstream in any "
                                "e-commerce or inventory system.\n\nTo achieve this, I need to examine the source code directly. I've "
                                "identified that the relevant logic for quantity validation is likely contained within a function "
                                "named `validate_quantity`. Based on my indexing or prior knowledge of this codebase, I know this "
                                "function resides in `shop/validation.py`. I'll proceed by reading a section of this file that "
                                "encompasses the `validate_quantity` function. I'm aiming for a contextually rich view, so I'll "
                                "fetch lines from around where I expect the function to start. My tool call will be to `read_file`, "
                                'specifying the path as `"shop/validation.py"`. To ensure I capture the function definition and its '
                                "immediate surrounding logic, I'll set `start_line` to `1` and `end_line` to `30`. This range should "
                                "provide me with sufficient context to analyze the function's implementation.\n\nOnce I have the "
                                "content of `shop/validation.py` for those lines, I will meticulously review the `validate_quantity` "
                                "function to observe how it explicitly checks for and handles zero and negative quantity inputs. "
                                "This will involve looking for conditional statements (`if`, `elif`, `else`) and any associated "
                                "error-raising mechanisms or default behaviors.\n\n"
                            ),
                            "thought": True,
                        },
                        {
                            "text": (
                                "I will read the `shop/validation.py` file to see how `validate_quantity` handles zero and negative "
                                "quantities."
                            ),
                        },
                        {
                            "functionCall": {
                                "name": "read_file",
                                "args": {"start_line": 1, "end_line": 35, "path": "shop/validation.py"},
                                "id": "call_1455553",
                            },
                            "thoughtSignature": GEMINI_3_1_PRO_PREVIEW_MESSAGES_THOUGHT_SIGNATURE_0,
                        },
                    ],
                },
                "finishReason": "STOP",
            },
        ],
        "usageMetadata": {
            "promptTokenCount": 242,
            "candidatesTokenCount": 59,
            "totalTokenCount": 499,
            "trafficType": "ON_DEMAND",
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 242}],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 59}],
            "thoughtsTokenCount": 198,
        },
        "modelVersion": "gemini-3.1-pro-preview",
        "createTime": "2026-10-15T01:13:40.675781Z",
        "responseId": "xCjQasWfKcyL9LsPx7HAqQ8",
    },
    expected_litellm_response={
        **MESSAGES_BRIDGE_RESPONSE,
        "id": "xCjQasWfKcyL9LsPx7HAqQ8",
        "model": "vertex_ai/gemini-3.1-pro-preview",
        "usage": {"input_tokens": 242, "output_tokens": 257},
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "**My Thought Process on Quantities in the Shop Module**\n\nMy immediate goal here is to gain a "
                    "precise understanding of how the `shop` module, specifically within its `validation.py` file, "
                    "handles the input of item quantities, with a particular focus on zero and negative values. This is "
                    "a critical area for ensuring data integrity and preventing potential issues downstream in any "
                    "e-commerce or inventory system.\n\nTo achieve this, I need to examine the source code directly. I've "
                    "identified that the relevant logic for quantity validation is likely contained within a function "
                    "named `validate_quantity`. Based on my indexing or prior knowledge of this codebase, I know this "
                    "function resides in `shop/validation.py`. I'll proceed by reading a section of this file that "
                    "encompasses the `validate_quantity` function. I'm aiming for a contextually rich view, so I'll "
                    "fetch lines from around where I expect the function to start. My tool call will be to `read_file`, "
                    'specifying the path as `"shop/validation.py"`. To ensure I capture the function definition and its '
                    "immediate surrounding logic, I'll set `start_line` to `1` and `end_line` to `30`. This range should "
                    "provide me with sufficient context to analyze the function's implementation.\n\nOnce I have the "
                    "content of `shop/validation.py` for those lines, I will meticulously review the `validate_quantity` "
                    "function to observe how it explicitly checks for and handles zero and negative quantity inputs. "
                    "This will involve looking for conditional statements (`if`, `elif`, `else`) and any associated "
                    "error-raising mechanisms or default behaviors.\n\n"
                ),
                "signature": "",
            },
            {
                "type": "text",
                "text": (
                    "I will read the `shop/validation.py` file to see how `validate_quantity` handles zero and negative "
                    "quantities."
                ),
            },
            {
                "type": "tool_use",
                "id": "call_1455553",
                "name": "read_file",
                "input": {"start_line": 1, "end_line": 35, "path": "shop/validation.py"},
                "provider_specific_fields": {"signature": GEMINI_3_1_PRO_PREVIEW_MESSAGES_THOUGHT_SIGNATURE_0},
            },
        ],
    },
)


GEMINI_4_ARGON_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/gemini-4-argon"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/google/models/gemini-4-argon:generateContent",
    expected_provider_headers={"content-type": "application/json", "authorization": "Bearer scripted-token"},
    expected_provider_request={
        **VERTEX_AI_GEMINI_GENERATE_CONTENT_REQUEST,
        "system_instruction": {
            "parts": [
                {
                    "text": (
                        "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. "
                        "Explain which file you need next, then call a read-only tool. Never change files. Use the messages "
                        "client for this project review. Consider zero, negative and non-integer quantities before choosing "
                        "the next file to inspect."
                    ),
                },
            ],
        },
    },
    mock_provider_response={
        **VERTEX_AI_GEMINI_GENERATE_CONTENT_RESPONSE,
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": (
                                "**My Thought Process on Handling Quantity Validation**\n\nMy primary objective is to meticulously "
                                "understand how the system currently manages the validation of product quantities, specifically "
                                "focusing on how it addresses zero and negative values. To achieve this, I need to first dive into "
                                "the `shop/validation.py` file. This will provide me with the foundational knowledge of the existing "
                                "logic and the rules that govern quantity inputs.\n\nFollowing the system's instructions, my next step "
                                "is to explicitly state which file I require for this understanding and then invoke the `read_file` "
                                "tool to access `shop/validation.py`. I must also keep in mind the overarching directive to consider "
                                "zero, negative, and non-integer quantities throughout this process, as this will be crucial when I "
                                "eventually propose any solutions or fixes. It's important to remember that I am not to alter any "
                                "files, only to read and analyze them, and to communicate my progress and needs via the provided "
                                "messages client.\n\n"
                            ),
                            "thought": True,
                        },
                        {
                            "text": (
                                "I will read `shop/validation.py` next to inspect how `validate_quantity` handles zero, negative, "
                                "and non-integer quantities."
                            ),
                        },
                        {
                            "functionCall": {
                                "name": "read_file",
                                "args": {"end_line": 50, "start_line": 1, "path": "shop/validation.py"},
                                "id": "call_258575",
                            },
                            "thoughtSignature": GEMINI_4_ARGON_MESSAGES_THOUGHT_SIGNATURE_0,
                        },
                    ],
                },
                "finishReason": "STOP",
            },
        ],
        "usageMetadata": {
            "promptTokenCount": 412,
            "candidatesTokenCount": 69,
            "totalTokenCount": 604,
            "trafficType": "ON_DEMAND",
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 69}],
            "thoughtsTokenCount": 123,
        },
        "modelVersion": "gemini-4-argon",
        "createTime": "2026-10-15T01:13:52.985186Z",
        "responseId": "0CjQauKQPNyFpucPldSPiAY",
    },
    expected_litellm_response={
        **MESSAGES_BRIDGE_RESPONSE,
        "id": "0CjQauKQPNyFpucPldSPiAY",
        "model": "vertex_ai/gemini-4-argon",
        "usage": {"input_tokens": 412, "output_tokens": 192},
        "content": [
            {
                "type": "thinking",
                "thinking": (
                    "**My Thought Process on Handling Quantity Validation**\n\nMy primary objective is to meticulously "
                    "understand how the system currently manages the validation of product quantities, specifically "
                    "focusing on how it addresses zero and negative values. To achieve this, I need to first dive into "
                    "the `shop/validation.py` file. This will provide me with the foundational knowledge of the existing "
                    "logic and the rules that govern quantity inputs.\n\nFollowing the system's instructions, my next step "
                    "is to explicitly state which file I require for this understanding and then invoke the `read_file` "
                    "tool to access `shop/validation.py`. I must also keep in mind the overarching directive to consider "
                    "zero, negative, and non-integer quantities throughout this process, as this will be crucial when I "
                    "eventually propose any solutions or fixes. It's important to remember that I am not to alter any "
                    "files, only to read and analyze them, and to communicate my progress and needs via the provided "
                    "messages client.\n\n"
                ),
                "signature": "",
            },
            {
                "type": "text",
                "text": (
                    "I will read `shop/validation.py` next to inspect how `validate_quantity` handles zero, negative, "
                    "and non-integer quantities."
                ),
            },
            {
                "type": "tool_use",
                "id": "call_258575",
                "name": "read_file",
                "input": {"end_line": 50, "start_line": 1, "path": "shop/validation.py"},
                "provider_specific_fields": {"signature": GEMINI_4_ARGON_MESSAGES_THOUGHT_SIGNATURE_0},
            },
        ],
    },
)

CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQS/AgKEggkEAIYAjgBQgh0aGlua2luZxIMntkC1SEYml870h/oGgwWj22/kYogY/ZE9XkiMCpGoiQ9qbRcZP6pwQJMdte7s7GIra6Un0A4"
    "hhlNfG1GdNTRlqWhhNtmQttaBOQb6iqXCFp11VZBgPROJxyHIIUz/fWbkoFv92s+6OsC+CnDKfsBM8Wvf7yBLArb4Xuw5wFTMBYPhcGFLozs"
    "J+PBDy3Cf9tZsSl9w6drzWUvgc0ixpWGtQ4GLQfIw8xZ2H4wb7I5XSeBcak2ZlOymIW6HfRpoCd9NBWmey5rFrElVBriI9rI1c2YS9/KPkYg"
    "q0uZn1pqoNltokIDzdc6aw3RXzPWjbvZFkNUNc44CAyJq+UFmJb7ajjcWPqk11PR/1GURrPmRKdoCgUxgsSt8ojIA7cxOD+eC23mqWiB8YMe"
    "Q0T3kxAI+QNADkX74F4XfGoBCpRjKGLNbt6OqBDIX9jdsJ+Ed8s2AGAnZyHHg8dEG62kKyPsRefIh3ZZmluPfS8gfnE7ChtpbzHAwJ6xdTyQ"
    "klw898VddEqGrxVzUWt4xDd1vRrzIYXu0ThpMPCGveGVSA7zPP4YY7pIzFSGdqNLbyhQOGsUgDiDZaIco7JOZ5fkfAHfZOMQyJlGCqRgpT/a"
    "VCmd0lf71HnpeztrYDf0ATfoANkUXnUU4qcS8Ykuz7mAdCcxGT6ampmyiUKJFQmpJh/tcdqpRWexqT4VT3mAoKp0UuQa4efTn1PLXVYyQFQ4"
    "qTjZAj8LZFI3czwqhY9rO/GX46ZcRjqzhETDuSYUN5LyZWD35XHiOJnCRn8vgyMbEkV3gH2ZaNkJLp4IHyKQuPdGNBz97Z3nsiIyl2NQkgBg"
    "gTv8ZDqRvRUzzvLQA/QClas0Mun01MxwoBP99erIWTsMPMDIKNMI808cDbNkrmmcuhENiCilzhbjEXAJykkgAot/1Nq8V02t9hi/LaKyZT9I"
    "LNS/jEFJGbR9Mk45Dez3pLk+fQA+yxBfYgadP4YZOrizTIJ8C/pprl0nIGgrM+UOwBuZosyzM4Nynh2bY5Sahn4rR9rhaQsTNKojcAR3vBoO"
    "a2vY2ScD2yZwoyOJQQHO1V7sEOKRL48G2FkOVw+pTgAtqOWhoKE2Vbq0Vx6VKSWmx4Aho8IZjD75tnDWNlpQmLF6LDshRFcWQ7baFyPGPF1e"
    "k13SZDN8kurXVyqvHqMu4I8n8uHiliF8TjmzEt1hI3whZxUkPn93QfY71zg6utU0WBWaUgUJuE2rGTFpE+sADWm7peuJen0GNMJo4xxdigBx"
    "TzUEFO8poeGEbzRGVv17rggCZ2o4y7TqgylBfSXmUADHaSzuL/vu95mASRShP5siNSrTQ6XA13KjxUjcvrm2jMpeFNJoM5b+QrKVpw4aQ1PU"
    "P73oW3pvfbPLBupPgDTia7kkWgoCMDJTYIIGWN/QuZUXcoDKEHMa8YyUe879spaisoY26nE+SfU02MHDlb/8DSpg9x/eEgXHNtevrkInS7sk"
    "p7D0kTwEar4R0LRHjZ58TNL4KBgB"
)


CLAUDE_SONNET_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/claude-sonnet-5-6@default"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-sonnet-5-6@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        **VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the messages client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
        "stream": False,
        "tools": [
            {
                "name": "search_files",
                "description": "Search source and test files for a literal term.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query", "paths"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_file",
                "description": "Read a range of lines from a project file.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            },
        ],
        "messages": [
            {
                "role": "user",
                "content": "The checkout rejects quantities of zero. Find the validation code and its tests.",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will locate the quantity validation and its tests."},
                    {
                        "type": "tool_use",
                        "id": "toolu_synthetic_search_01",
                        "name": "search_files",
                        "input": {"query": "quantity", "paths": ["shop/", "tests/"]},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_synthetic_search_01",
                        "content": '{"matches": [{"path": "shop/validation.py", "line": 18, "text": "def validate_quantity(quantity):"}, {"path": "tests/test_validation.py", "line": 7, "text": "def test_zero_quantity():"}]}',
                    },
                    {
                        "type": "text",
                        "text": "Read the validation file first so we can understand how zero and negative quantities are handled.",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    },
                ],
            },
        ],
    },
    mock_provider_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-sonnet-5-6",
        "id": "msg_vrtx_011CiSSvF94j45THb9aVEyxJ",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation file first, so I'm planning to check shop/validation.py, starting with the function around line 18 and reading lines 1 to 60. I'll also keep zero, negative, and non-integer quantities in mind before picking the next file. There's a stray line about using the messages client for the project review that I'm not sure applies here.\n\nI'm weighing the ambiguous instruction about the messages client, which doesn't map to any tool I have, so I'll set it aside. I still need to keep zero, negative, and non-integer quantities in mind before I choose the next file to read.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": 'I need `shop/validation.py` next, because `validate_quantity` is defined there. I\'ll check how it handles zero, negative values and non-integers (such as `1.5`, `"2"`, `None` or `True`).',
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01ASRTxRjDxxHJ131ABMv9Jr",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 373,
            "output_tokens_details": {"thinking_tokens": 204},
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "id": "msg_vrtx_011CiSSvF94j45THb9aVEyxJ",
        "model": "vertex_ai/claude-sonnet-5-6@default",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation file first, so I'm planning to check shop/validation.py, starting with the function around line 18 and reading lines 1 to 60. I'll also keep zero, negative, and non-integer quantities in mind before picking the next file. There's a stray line about using the messages client for the project review that I'm not sure applies here.\n\nI'm weighing the ambiguous instruction about the messages client, which doesn't map to any tool I have, so I'll set it aside. I still need to keep zero, negative, and non-integer quantities in mind before I choose the next file to read.\n\n",
                "signature": CLAUDE_SONNET_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "text",
                "text": 'I need `shop/validation.py` next, because `validate_quantity` is defined there. I\'ll check how it handles zero, negative values and non-integers (such as `1.5`, `"2"`, `None` or `True`).',
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01ASRTxRjDxxHJ131ABMv9Jr",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 373,
            "output_tokens_details": {"thinking_tokens": 204},
            "speed": "standard",
        },
    },
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0: Final = (
    "CAQSwgUKEggkEAIYAjgBQgh0aGlua2luZxIMP8Ua2tBCtW4Jn7G+Ggzf0zxYiPBk/HDkBGciMNqOcw4VABCbtnW176VUYfqv1hgzTmvJgxjr"
    "QdgQpAeAO/PE6TE5XIrnbuXM8GpFrSrdBL2nlal5L6UD7WTbbqCwrPbD5+Bigl2pbCoeDb099I1XKd+mLa12rGX4A1KGUBJn0m/1fif7HN7m"
    "L0+jncoMFwhPjDWgD/CJwWjlA2BKyNHzdZkVcSZ1sMTyXV081EJeEm1hr7g9CXqeQczPYC3cxtg9N7lbCN4vS1RaTU3BVWqK/mRgD4e6/U24"
    "WjGkrmw9C4TpiT5FF6easRx/cNYQp88jFwUidXuiw6jjLCCPclHR3jOd4dLqRVaFohl6i/svZhK7x40bJ+vG8jOAA7M/lvF8Fo8dvA8fEzPb"
    "d9LD+f+M3K/AsbFJSdpJxOImST6zYXH+qhY5QANdTkMCVDBOR63AynDZfhDShC4DdrwEDmssPvJWvHJ6WGM0jtwOrd7mli+d1K03SuzGN/jl"
    "aY5uFSiatFrOeAOv/xICPijAs4A2tY5eiUk9x9yDy20zOiEjFAKeH7V3ZJwmouKJ/Y3HEf/C3SvGDlMiivlExYAUHLB5zB2UrpPzhBkhnFH9"
    "sbRvaGjqKfTQSHCsIc+m50Nb1WH8VZj1ABtjC5oEk7flsICebjI02pwKRJ0ACblNjk3W3phZ//x+6CDwCKaP0C28VLo/RKKuNCgEkXvvQ436"
    "vksnKYWGGzrMDaXzZWDiPAvmMx8sHWxU0I/QrFNoiJ/aiuyfNCBkMXypdzAe/eFdefc4JC94UJUgRep5Adi6YIVonLdY1aNLAJbJMWxf8V3d"
    "cJdddeAQPvKX4hZmLnbhI3n/0SIkw+5qHd5B/ecGh+4cb/b4BF8XoQaR69ZKDv6Ln5RdHp79d71ozVVZF5H0GAE="
)

CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1: Final = (
    "CAQS4QgKEwgkEAIYAjgBQgluYXJyYXRpb24SDHrsqDf1xyrkqvz/QxoMRYDUr2zPZLPPiEiwIjBW5q6vorrh5RxMuKkX/zO7nk+5KrPSnAEr"
    "12NRJ4lt92ck+rvg6PtXax+FNYYWo80q+wc5DK/OM0lPoMKeVBvvUmuoyqgowrtuSQeYDaTFB78c/6XCzFUFoUTxyVo+lLpAjESrSlo/B49d"
    "fLPbGLfd7xQCyohx3Qwv/sOJxwXS1nCZwrn+bnvY2Oc2wt8Zq2Po5BGo7jRMpZADL6b8MVAZ18GnwMZKjuoMYFukRnRdjx6eyP+dfRVPiSQA"
    "selxk2EVuvQLbPos+r7KDTBDeB9XxzeOkOfJ8Rqph+qPt2xHU2Yh7lwXMotH2GWBCH31hbtyWFBdC1DKVMbZZM6F6yWVw0GLbSUbIyDQw8/x"
    "kgaOwRjIv925dOycjuwr9fdWLAQpS/Rc+k9U/AZbZ0bTd1ojjuRoemwn7HUR2KPnXucgF+ayjjmQAg5kFmjLrHcFBaXWS3dglB89x+IbmUbw"
    "m4GzxK32CKT2yvHzv4Zroxsy3cPa9ZjURtdr+ZsXioX964XNCjRgXocdKaMApSOxKzW1kSYEtK2H0aQRkyy9ushe8ga3fZ1m8zhJwTp0Mt3i"
    "gt0JH5e5gEr/4fR19F8C7Ejk18Eza8UlBzo9qkDqpFifTEhYTW5+w+/jyVQxvrEcp6MjdvTbgw0l3jw6zTVceIXYseHYO9X/VoiMYq4wIOsa"
    "HMNc1GWcSLjGVg7AwatUmlKnycTabjdHdQdsawxYGMIkj+NycxZvmmnBme1BGqhWXkDjILgx0VDeouej/wYkSBvxnGNhk5Vj2Gjk30FtnF+s"
    "h3Y0P/3e5e8Inz66A8WWU+sAhrvE5hjx0o+QPHkXvZYaqOYwdJUbq9kb3BVKlLOdBV1rEnYDDYOfbyT5WWZZgB8vTiLA/HevslmGgtbCUt14"
    "XpIfGBvo6Mk05DuzuPAinrofEX/5HYM+qwz5NFg+tbHeznJnJKN2kb0NuJztZMzZXmF1Je0lFKtYwrHQ825PdrZP95Umj5t0osP8iK9Fi6pa"
    "nhr2/JK1B4P+hVc++6P0Aq0hPI5lVd8y+T02SAc/2DXfmDN2HwDF45Dtg2glYPr7kaA9Nm/cs5XoquoySqOZfp6MajTq2Tg9gBMvkEZFJBI3"
    "Qz5xdLLC9mPouAjvsX44HBFxnHwrFTawj3sBs+7V6HXtoox7e+YYZGL2ho7bdeQqjbsck/we5yEJ1hF5yIiVSAmwUtLdxYmBTraLgHc2XqEY"
    "3Tqt/Q1BLLMKoK1f92bOKLngrrGyK9vhQgnk2FWssFRLExdZ9LiAZMDXd8URDnjb7CBqyypnlGdLsfiT/duJQdsMw7R61vHcBkJxOG91v01x"
    "iaWYRUyxBih8lpCg1X7NIuMyum5XoaJbFN6Pj7fdoW8iq9BrQx49OuDazTiD51ttnAPTwLE2671EMan71tpnUe8zrimcAsB7XRgB"
)


CLAUDE_OPUS_5_6_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/claude-opus-5-6@default"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-opus-5-6@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        **VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the messages client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
        "stream": False,
        "tools": [
            {
                "name": "search_files",
                "description": "Search source and test files for a literal term.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query", "paths"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_file",
                "description": "Read a range of lines from a project file.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            },
        ],
        "messages": [
            {
                "role": "user",
                "content": "The checkout rejects quantities of zero. Find the validation code and its tests.",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will locate the quantity validation and its tests."},
                    {
                        "type": "tool_use",
                        "id": "toolu_synthetic_search_01",
                        "name": "search_files",
                        "input": {"query": "quantity", "paths": ["shop/", "tests/"]},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_synthetic_search_01",
                        "content": '{"matches": [{"path": "shop/validation.py", "line": 18, "text": "def validate_quantity(quantity):"}, {"path": "tests/test_validation.py", "line": 7, "text": "def test_zero_quantity():"}]}',
                    },
                    {
                        "type": "text",
                        "text": "Read the validation file first so we can understand how zero and negative quantities are handled.",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    },
                ],
            },
        ],
    },
    mock_provider_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-opus-5-6",
        "id": "msg_vrtx_011CiSSuwk4EewZPQWm2Cq1X",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation file first, since that's what the user asked for, and I'll explain which file I'm opening before making the call. I could read the tests alongside it, but I'll stick to the validation file for now. I also need to think through how the function handles zero, negative, and non-integer inputs before I settle on an approach.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading `shop/validation.py` next to check how `validate_quantity` handles zero, negatives, and non-integer values.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_016xytqJ5td1qaSMJXiv8cMb",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 365,
            "output_tokens_details": {"thinking_tokens": 64},
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "id": "msg_vrtx_011CiSSuwk4EewZPQWm2Cq1X",
        "model": "vertex_ai/claude-opus-5-6@default",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation file first, since that's what the user asked for, and I'll explain which file I'm opening before making the call. I could read the tests alongside it, but I'll stick to the validation file for now. I also need to think through how the function handles zero, negative, and non-integer inputs before I settle on an approach.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "I'm reading `shop/validation.py` next to check how `validate_quantity` handles zero, negatives, and non-integer values.\n\n",
                "signature": CLAUDE_OPUS_5_6_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_016xytqJ5td1qaSMJXiv8cMb",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 872,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 872, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 365,
            "output_tokens_details": {"thinking_tokens": 64},
            "speed": "standard",
        },
    },
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0: Final = (
    "CAQS/QYKEggkEAIYAjgBQgh0aGlua2luZxIMYXu8IU3BxaKLcsHRGgxwsRrc5a5l9+8vbJMiMGQTbRUTlBsn+XIsd1fEzbNtFpDG33zIcohO"
    "q1BywhJMJwnZmssg6dx9cRy7cI99wiqYBkpt0W1hTXyvhLSmqPDjfIFhPvNQqq+SdzVJTQh7rfmdKekoomzJaw3ghZpFR65Ofb2cbopYcC4Y"
    "XnisbhmSvJswlXfEqJeKwvlqnTcTBRUIOCesTiJo9VqP0tPzbCfZAKGdA1Od4FJ1ssprV/QIgupBgntEOJ+x24USDoyfTPq4U6EBMubixSKs"
    "lF4tQlmosbnOuGBElNClfjrCklaEyIVmcgnWuwUBenor/9gRkrlxDoCP+nZ7cog4e2Hqdug7drmlsmEO0evjlCy/R/L3EsEsQEi5PaTn9aAO"
    "jFzUCDxjMNGV//W76wTUDco9/8LqF9n6sTui/qoaPJpO9hi9B6TfcYqQBV8AbACsoaIf6oeN7SCM6Mnz3oXigTl5YkgtoVWBGPvVBoRrKmc/"
    "5d32LLvswx3BnUpuRW/K8aJ4YUJs/H80c6wOpYXYyhxtUENT/FtkYiO8MoqqxuM9ukH7/cU1xKiNxGVS+BqYGUjWW5fMjLNDtNAFzfeMEtMo"
    "+IJ3+ozrpB7cxpLoeQ2LSe46QFofDgdVocITapP2rDJ7XQru7kFh7A3doiWXrLZEvd6YirAE5AoyJvwLfkWP5u4WjauZu6FtIsQovmAWQO5z"
    "dZIUMLw55mmWYAWhPwgRjLg3fO2HD3XPoKPJQxK75TZ1xfWmk1gMvzSN2qoqKGi0dTa8A0jNXersMlF7wn2TdIqPeF3BMOGvaPnSRH3nCvbS"
    "pOIY3CRYhS1Ix9eLTQvaiZa1gOqxV8JXTaDX+l4NhFeZ+9bvlMZT3WwKAPfdmxlvrXDUazwbTarK9Ef43RT6GJFBob5IVeosAJrUcB5mg7KN"
    "pYWFrebVsAXrZJvKXhi7PBys4FNZKgk/A/kO1wkndV0HzDY744kYklAfPJ+rd/CRqVdNWWx7ABgYZv/mWzrqYW0Z1PAm8QV1gAnA1OvRWUfM"
    "ElxbE8rINH7XGmzlcI4X7UXWpGk6M/azEYls5p+yLSfFvER7PqkRpLnGYPGeUrKfLs3IQy/Hp1EInOCqqQRWmI7+Wg12qER3TwTBRHajBUY7"
    "o1T8CwS5FBgB"
)

CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1: Final = (
    "CAQSoQYKEwgkEAIYAjgBQgluYXJyYXRpb24SDBRZJPi0jqva1IGbSxoMmTP1qQgV89U9PD1lIjDJmVPYSi6U+aXJubULuptmey2lRpxX4GI2"
    "FbDKTTOfrSxy5L92y2bRHZSbC9tbNQQquwVtfddsUtNlSP5dE8CbxcmxbDIHUku12fDYgNUJxbYj4EvcnyGEnGmlLdZTPxvsGn+WauoYjbxV"
    "6ic/DQzKlM6AAdTDzwkEnYh3lKuu1ReFOEvT6d45obJRXRX2wiO7lw6vFiMIOk/iccfXmC8/Um4Hu0UQgGLaBLIYdM/We7ynhcapxY4R6N38"
    "f98QJVHIYmodZhThybepbByMU2BhribqWwFs++jNXXWWH/ajmolFfm1hHzKxuVEV3iaTAs9OGKqnJ4bHlltS/8kvCEyqhhTW64EzApRmMZRA"
    "gXD5zwz4ixQKwtFYQQuQ9SwoClYkHaYuJ2kj8a6phwp25/vMma251g1qCMP2Fzr/onrZx/6XJ7hKn5diH9e52BHueNhLsGZ/UGZje3da77Nx"
    "OC3j47Loqp2/xGmHgUcCDbNrBJfdevbB7Bk6eYH/eYGanWXkxk9vgbFLs8Nxyt9bXLEshV+H9KxEtEIgUUSSt4hDll5MrRLmsYXekoVgLwAG"
    "0bTHOgWjXK+DFlArCVLtT51KEolI0+Wr8jr+sj87I64fcuIwsTKokXkWWCreVA1wbE0ivY7FjK30yC2042EKLpMC3WmWwmA9RfasEMPRJpvm"
    "e0vP+q1ZUm5nmOrG6Mg1QcOjV6Wt1cJki1kKK7rG8jds2l1o4WweY4P3qMVnzbryf0W0NNOIIRBHiaU5bYfhYKBFWpmcCYdYkKd2I7qYdnap"
    "soHNyV51uAx6TgxzqJVvvIWN4iLXssmH0RDJFS2XzkwtqdKEkT/FW1sFBqPipkDO2uIBxcWwpumGsId1WAC5k2lOshWDHIqouecsqjZP4Nez"
    "47u0mTCnJ6XTqucLqlxdnc4laA2JgQe6+y1ZqLecltItAf0oMB4HOr07neOdglWlSHiN6oVxmxYcCx6cOAR+Y91THDnffLrsqzmVcIIYAQ=="
)


CLAUDE_FABLE_5_2_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "vertex_ai/claude-fable-5-2@default"},
    expected_provider_endpoint="/v1/projects/synthetic-vertex-project/locations/global/publishers/anthropic/models/claude-fable-5-2@default:rawPredict",
    expected_provider_headers={"authorization": "Bearer scripted-token", "content-type": "application/json"},
    expected_provider_request={
        **VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST,
        "system": [
            {
                "type": "text",
                "text": "You help maintain a synthetic Python project. Read the relevant files before suggesting a fix. Explain which file you need next, then call a read-only tool. Never change files. Use the messages client for this project review. Consider zero, negative and non-integer quantities before choosing the next file to inspect.",
            }
        ],
        "stream": False,
        "tools": [
            {
                "name": "search_files",
                "description": "Search source and test files for a literal term.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query", "paths"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_file",
                "description": "Read a range of lines from a project file.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            },
        ],
        "messages": [
            {
                "role": "user",
                "content": "The checkout rejects quantities of zero. Find the validation code and its tests.",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will locate the quantity validation and its tests."},
                    {
                        "type": "tool_use",
                        "id": "toolu_synthetic_search_01",
                        "name": "search_files",
                        "input": {"query": "quantity", "paths": ["shop/", "tests/"]},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_synthetic_search_01",
                        "content": '{"matches": [{"path": "shop/validation.py", "line": 18, "text": "def validate_quantity(quantity):"}, {"path": "tests/test_validation.py", "line": 7, "text": "def test_zero_quantity():"}]}',
                    },
                    {
                        "type": "text",
                        "text": "Read the validation file first so we can understand how zero and negative quantities are handled.",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    },
                ],
            },
        ],
    },
    mock_provider_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "model": "claude-fable-5-2",
        "id": "msg_vrtx_011CiSSuf5hGpSYokiDh4WA2",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation file first, so I'll make a single read-only call to shop/validation.py, focusing on the function near line 18 and the lines around it. I'll hold off on any parallel calls since the request is to handle validation first.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "Next I'm reading `shop/validation.py` from the top, since `validate_quantity` sits at line 18 and the imports and helpers there affect how zero, negative, and non-integer quantities get handled.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01ErmP74U19AP1yPCdywV4e4",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 294,
            "output_tokens_details": {"thinking_tokens": 114},
            "speed": "standard",
        },
    },
    expected_litellm_response={
        **VERTEX_AI_ANTHROPIC_MESSAGES_RESPONSE,
        "id": "msg_vrtx_011CiSSuf5hGpSYokiDh4WA2",
        "model": "vertex_ai/claude-fable-5-2@default",
        "content": [
            {
                "type": "thinking",
                "thinking": "I need to read the validation file first, so I'll make a single read-only call to shop/validation.py, focusing on the function near line 18 and the lines around it. I'll hold off on any parallel calls since the request is to handle validation first.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_0,
            },
            {
                "type": "thinking",
                "thinking": "Next I'm reading `shop/validation.py` from the top, since `validate_quantity` sits at line 18 and the imports and helpers there affect how zero, negative, and non-integer quantities get handled.\n\n",
                "signature": CLAUDE_FABLE_5_2_THINKING_SIGNATURE_1,
            },
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01ErmP74U19AP1yPCdywV4e4",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 60},
            },
        ],
        "usage": {
            "input_tokens": 4,
            "cache_creation_input_tokens": 873,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 873, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 294,
            "output_tokens_details": {"thinking_tokens": 114},
            "speed": "standard",
        },
    },
)
