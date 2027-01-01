from typing import Final

from integration._support.responses_prompt import with_leading_system_message
from integration.translation.case import TranslationTestCase
from integration.translation.messages.templates import MESSAGES_BRIDGE_RESPONSE, MESSAGES_REQUEST
from integration.translation.templates.azure import AZURE_RESPONSES_BRIDGE_REQUEST_CAPTURED, AZURE_RESPONSES_RESPONSE
from pydantic import JsonValue

GPT_5_4_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure/gpt-5.4",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/openai/deployments/gpt-5.4/chat/completions?api-version=2025-04-01-preview",
    expected_provider_headers={
        "content-type": "application/json",
        "api-key": "synthetic-azure-key",
        "authorization": "Bearer synthetic-azure-key",
    },
    expected_provider_request={
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "model": "gpt-5.4",
        "max_completion_tokens": 64,
    },
    mock_provider_response={
        "choices": [
            {
                "content_filter_results": {
                    "defender_for_ai": {
                        "detected": False,
                        "filtered": False,
                        "details": {
                            "evaluation": "unavailable",
                            "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                        },
                    },
                    "hate": {"filtered": False, "severity": "safe"},
                    "protected_material_code": {"detected": False, "filtered": False},
                    "protected_material_text": {"detected": False, "filtered": False},
                    "self_harm": {"filtered": False, "severity": "safe"},
                    "sexual": {"filtered": False, "severity": "safe"},
                    "violence": {"filtered": False, "severity": "safe"},
                },
                "finish_reason": "stop",
                "index": 0,
                "logprobs": None,
                "message": {"annotations": [], "content": "Hello.", "refusal": None, "role": "assistant"},
            }
        ],
        "created": 1797864864,
        "id": "chatcmpl-ExZ4KnqbQiPmnvyzUUquc4GRZvVbr",
        "model": "gpt-5.4-2026-03-05",
        "object": "chat.completion",
        "prompt_filter_results": [
            {
                "prompt_index": 0,
                "content_filter_results": {
                    "defender_for_ai": {
                        "detected": False,
                        "filtered": False,
                        "details": {
                            "evaluation": "unavailable",
                            "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                        },
                    },
                    "hate": {"filtered": False, "severity": "safe"},
                    "jailbreak": {"detected": False, "filtered": False},
                    "self_harm": {"filtered": False, "severity": "safe"},
                    "sexual": {"filtered": False, "severity": "safe"},
                    "violence": {"filtered": False, "severity": "safe"},
                },
            }
        ],
        "routing": {"serving_pipereplica": "d20261209011112-1322308d-default-r1-dp0-default"},
        "service_tier": "default",
        "system_fingerprint": None,
        "usage": {
            "completion_tokens": 5,
            "completion_tokens_details": {
                "accepted_prediction_tokens": 0,
                "audio_tokens": 0,
                "reasoning_tokens": 0,
                "rejected_prediction_tokens": 0,
            },
            "prompt_tokens": 19,
            "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0},
            "total_tokens": 24,
        },
    },
    expected_litellm_response={
        "id": "chatcmpl-ExZ4KnqbQiPmnvyzUUquc4GRZvVbr",
        "type": "message",
        "role": "assistant",
        "model": "azure/gpt-5.4",
        "stop_sequence": None,
        "usage": {"input_tokens": 19, "output_tokens": 5},
        "content": [{"type": "text", "text": "Hello."}],
        "stop_reason": "end_turn",
        "stop_details": None,
    },
)

GPT_5_6_SOL_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure/gpt-5.6-sol",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/openai/deployments/gpt-5.6-sol/chat/completions?api-version=2025-04-01-preview",
    expected_provider_headers={
        "content-type": "application/json",
        "api-key": "synthetic-azure-key",
        "authorization": "Bearer synthetic-azure-key",
    },
    expected_provider_request={
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "model": "gpt-5.6-sol",
        "max_completion_tokens": 64,
    },
    mock_provider_response={
        "choices": [
            {
                "content_filter_results": {
                    "defender_for_ai": {
                        "detected": False,
                        "filtered": False,
                        "details": {
                            "evaluation": "unavailable",
                            "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                        },
                    },
                    "hate": {"filtered": False, "severity": "safe"},
                    "protected_material_code": {"detected": False, "filtered": False},
                    "protected_material_text": {"detected": False, "filtered": False},
                    "self_harm": {"filtered": False, "severity": "safe"},
                    "sexual": {"filtered": False, "severity": "safe"},
                    "violence": {"filtered": False, "severity": "safe"},
                },
                "finish_reason": "stop",
                "index": 0,
                "logprobs": None,
                "message": {"annotations": [], "content": "Hello.", "refusal": None, "role": "assistant"},
            }
        ],
        "created": 1797864868,
        "id": "chatcmpl-ExZ4OKj8zkwzGJAmYL6qQzfY4cpj6",
        "model": "gpt-5.6-sol-2026-07-09",
        "object": "chat.completion",
        "prompt_filter_results": [
            {
                "prompt_index": 0,
                "content_filter_results": {
                    "defender_for_ai": {
                        "detected": False,
                        "filtered": False,
                        "details": {
                            "evaluation": "unavailable",
                            "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                        },
                    },
                    "hate": {"filtered": False, "severity": "safe"},
                    "jailbreak": {"detected": False, "filtered": False},
                    "self_harm": {"filtered": False, "severity": "safe"},
                    "sexual": {"filtered": False, "severity": "safe"},
                    "violence": {"filtered": False, "severity": "safe"},
                },
            }
        ],
        "routing": {"serving_pipereplica": "d20261218110417-286d9ef3-prefill-r10-dp0-prefill"},
        "service_tier": "default",
        "system_fingerprint": None,
        "usage": {
            "completion_tokens": 5,
            "completion_tokens_details": {
                "accepted_prediction_tokens": 0,
                "audio_tokens": 0,
                "reasoning_tokens": 0,
                "rejected_prediction_tokens": 0,
            },
            "prompt_tokens": 19,
            "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
            "total_tokens": 24,
        },
    },
    expected_litellm_response={
        "id": "chatcmpl-ExZ4OKj8zkwzGJAmYL6qQzfY4cpj6",
        "type": "message",
        "role": "assistant",
        "model": "azure/gpt-5.6-sol",
        "stop_sequence": None,
        "usage": {"input_tokens": 19, "output_tokens": 5},
        "content": [{"type": "text", "text": "Hello."}],
        "stop_reason": "end_turn",
        "stop_details": None,
    },
)

GPT_5_6_LUNA_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={
        "model": "azure/gpt-5.6-luna",
        "max_tokens": 64,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "cache": {"no-cache": True},
    },
    expected_provider_endpoint="/openai/deployments/gpt-5.6-luna/chat/completions?api-version=2025-04-01-preview",
    expected_provider_headers={
        "content-type": "application/json",
        "api-key": "synthetic-azure-key",
        "authorization": "Bearer synthetic-azure-key",
    },
    expected_provider_request={
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "model": "gpt-5.6-luna",
        "max_completion_tokens": 64,
    },
    mock_provider_response={
        "choices": [
            {
                "content_filter_results": {
                    "defender_for_ai": {
                        "detected": False,
                        "filtered": False,
                        "details": {
                            "evaluation": "unavailable",
                            "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                        },
                    },
                    "hate": {"filtered": False, "severity": "safe"},
                    "protected_material_code": {"detected": False, "filtered": False},
                    "protected_material_text": {"detected": False, "filtered": False},
                    "self_harm": {"filtered": False, "severity": "safe"},
                    "sexual": {"filtered": False, "severity": "safe"},
                    "violence": {"filtered": False, "severity": "safe"},
                },
                "finish_reason": "stop",
                "index": 0,
                "logprobs": None,
                "message": {"annotations": [], "content": "Hello!", "refusal": None, "role": "assistant"},
            }
        ],
        "created": 1797864866,
        "id": "chatcmpl-ExZ4M5bp2aUtgiap3mqiTsoWexUzo",
        "model": "gpt-5.6-luna-2026-07-09",
        "object": "chat.completion",
        "prompt_filter_results": [
            {
                "prompt_index": 0,
                "content_filter_results": {
                    "defender_for_ai": {
                        "detected": False,
                        "filtered": False,
                        "details": {
                            "evaluation": "unavailable",
                            "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                        },
                    },
                    "hate": {"filtered": False, "severity": "safe"},
                    "jailbreak": {"detected": False, "filtered": False},
                    "self_harm": {"filtered": False, "severity": "safe"},
                    "sexual": {"filtered": False, "severity": "safe"},
                    "violence": {"filtered": False, "severity": "safe"},
                },
            }
        ],
        "routing": {"serving_pipereplica": "d20261215062400-6920f2aa-prefill-r13-dp0-prefill"},
        "service_tier": "default",
        "system_fingerprint": None,
        "usage": {
            "completion_tokens": 5,
            "completion_tokens_details": {
                "accepted_prediction_tokens": 0,
                "audio_tokens": 0,
                "reasoning_tokens": 0,
                "rejected_prediction_tokens": 0,
            },
            "prompt_tokens": 19,
            "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
            "total_tokens": 24,
        },
    },
    expected_litellm_response={
        "id": "chatcmpl-ExZ4M5bp2aUtgiap3mqiTsoWexUzo",
        "type": "message",
        "role": "assistant",
        "model": "azure/gpt-5.6-luna",
        "stop_sequence": None,
        "usage": {"input_tokens": 19, "output_tokens": 5},
        "content": [{"type": "text", "text": "Hello!"}],
        "stop_reason": "end_turn",
        "stop_details": None,
    },
)

GPT_6_LUNA_CONTENT_FILTERS: Final[JsonValue] = [
    {
        "blocked": False,
        "source_type": "prompt",
        "content_filter_raw": [],
        "content_filter_results": {
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
            "jailbreak": {"detected": False, "filtered": False},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 575, "check_offset": 0},
    },
    {
        "blocked": False,
        "source_type": "completion",
        "content_filter_raw": [],
        "content_filter_results": {
            "protected_material_text": {"detected": False, "filtered": False},
            "protected_material_code": {"detected": False, "filtered": False},
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 388, "check_offset": 0},
    },
]

GPT_6_LUNA_ENCRYPTED_CONTENT: Final = (
    "gAAAAABq0CO7N77UmN8oIxFPRrP2rvE9LuqnrGGHsFzckseHLpNB24KIlg0OKnfemaCgYarrVksxeJBKgoiQ79xkF1NR9RI8-82w"
    "4OGNB0ViGNYNA7nf5kOqOTrMh1_gHecIN0Evxn8I0meiqOds7h1biKfkiZlm19b-9r_Y2K--KXONVKFEbe8kP54_ka9KCxQ3_5Xn"
    "L4IRfRS7lsLfoMjORKnapkVSnMjueRVVOprw_897JJypeT61mzzBYM_18T6k68OE70JndMsr4GNRq4c_Lf_rSRoHg7_iFrdHsBdv"
    "MfN79dfp_PeLu5MZVRgcag-qM9aKUAvzhTD2-EutMw1C1ZNabU2S5Qa4RXq2OiU_iZljJI6JhpnJ9jT9g_M3W_0mklmFU2HBhQ6O"
    "csIFmPePVcSaQlmofKgvq2ZThSHyFpLsT15ftBL2ZMZ3OWeodDnkfRr2fY5NDM7v7U1TLcAx7xCnP88W03kyb3SuJGSsbPnYTGbN"
    "ZN7ye3SBJRkCMpRgUfguSYdC46mmMjPdvdkLnTWHZ23GOoDG5A2lffUJZ4WXNgPrMdG2FNThtHT0otHeDC75ahpa6i5xtqIsCGiF"
    "RVH_iSxhItArxFXoc7e6oBU9YxsgkUkyXW_zz6h5h5E6DoJz4QckOAdL8E3SwL1nu6ovpS3_QgeiHa5RewKs6WclFCxeiwiyXO6b"
    "fjhl_VtOA8KyWqkO-rt4T0RneV_bZHav6KoVanyCX-ZsAYj1WIhn4xEOXh6RdBjZJJB-yDw5cq6zdXkmN1hxs_nmA7hUemHkPclb"
    "2lGF41N28IwMpcXq1rx2jrw2XleLnqFVKwgCLysinS9erU2vRN1CmmDQrGl7C5lIOrfSVCpB2W_p3BZWNDKwAfF4i8uXCxy1_5-E"
    "jJ08CJXXYVchceOreHYNYxAXhVTHhJArQqVWQgTwJl9e_HhyA0OFZHojB54BjlkMr7QJMm9VE9LIkOJgRgIrtUM2ULIy1tZ-Ezuz"
    "Ey9HYx5NuUKe_12ExKuUVrQmaJ2HRHvj_pPcmSk6lOVrN5VvVBMj_KHd3MfkbUWVeVfzIsgWc149TexK6FPtvHGPxf_VQBdyA4Jl"
    "77dPp671wxH7puzy184LV1IMdxq5eY1JG4QdCOluIDkkqbw_qYEiKGNXImGnp9LsXCcYa6JivYmSAw_vgZ5YhO98L49aLEI6nT3H"
    "WRWuzY3H39aCkFdA8Y0DttzwXYvhz8UuenFgoGvIk0W7WSOLBxi6pSefdczpRizWLMm10zlrYVFvdMzUPEx7OyDUhSXag61gYcsm"
    "6L5mcXGb2cojThdHEXcFZg36bQYjQVJzu_ASlvN-Z9AFNajIIyw8qKx3Q8pRVg3HCpQcSyRiDhicvT_Gp8d0X7VhoAhG_-LPg4AO"
    "z7U985JqP0wB2dB4sYhRgMZpQ29x7wgvgjNtsyqbCA=="
)

GPT_6_LUNA_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure/gpt-6-luna"},
    expected_provider_endpoint="/openai/responses?api-version=2025-04-01-preview",
    expected_provider_headers={"content-type": "application/json", "api-key": "synthetic-azure-key"},
    expected_provider_request=with_leading_system_message(
        {**AZURE_RESPONSES_BRIDGE_REQUEST_CAPTURED, "model": "gpt-6-luna", "instructions": MESSAGES_REQUEST["system"]}
    ),
    mock_provider_response={
        **AZURE_RESPONSES_RESPONSE,
        "id": "resp_0534b0c3898d6d1b006ad023ba700c8195b63f1819ab327ab3",
        "created_at": 1792025530,
        "completed_at": 1792025531,
        "content_filters": GPT_6_LUNA_CONTENT_FILTERS,
        "instructions": MESSAGES_REQUEST["system"],
        "model": "gpt-6-luna",
        "output": [
            {
                "id": "rs_0534b0c3898d6d1b006ad023bb09b8819590793fe299bffdcf",
                "type": "reasoning",
                "content": [],
                "encrypted_content": GPT_6_LUNA_ENCRYPTED_CONTENT,
                "summary": [],
            },
            {
                "id": "msg_0534b0c3898d6d1b006ad023bb52f881958af6ee45425a3b25",
                "type": "message",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [],
                        "logprobs": [],
                        "text": (
                            "I need `shop/validation.py` next to see how it handles zero, negative, and "
                            "non-integer quantities."
                        ),
                    }
                ],
                "phase": "commentary",
                "role": "assistant",
            },
            {
                "id": "fc_0534b0c3898d6d1b006ad023bb83a881958d95537bd9e16f3e",
                "type": "function_call",
                "status": "completed",
                "arguments": '{"path":"shop/validation.py","start_line":1,"end_line":120}',
                "call_id": "call_G1yFCqI4OnAJbTANskb1ROdb",
                "name": "read_file",
            },
        ],
        "usage": {
            "input_tokens": 309,
            "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
            "output_tokens": 114,
            "output_tokens_details": {"reasoning_tokens": 50},
            "total_tokens": 423,
        },
    },
    expected_litellm_response={
        **MESSAGES_BRIDGE_RESPONSE,
        "id": "resp_0534b0c3898d6d1b006ad023ba700c8195b63f1819ab327ab3",
        "model": "azure/gpt-6-luna",
        "usage": {"input_tokens": 309, "output_tokens": 114},
        "content": [
            {
                "type": "redacted_thinking",
                "data": "litellm_encrypted_reasoning:" + GPT_6_LUNA_ENCRYPTED_CONTENT,
            },
            {
                "type": "text",
                "text": (
                    "I need `shop/validation.py` next to see how it handles zero, negative, and non-integer quantities."
                ),
            },
            {
                "type": "tool_use",
                "id": "call_G1yFCqI4OnAJbTANskb1ROdb",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 120},
            },
        ],
    },
)

GPT_6_1_SOL_CONTENT_FILTERS: Final[JsonValue] = [
    {
        "blocked": False,
        "source_type": "prompt",
        "content_filter_raw": [],
        "content_filter_results": {
            "defender_for_ai": {
                "detected": False,
                "filtered": False,
                "details": {
                    "evaluation": "unavailable",
                    "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                },
            },
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
            "jailbreak": {"detected": False, "filtered": False},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 575, "check_offset": 0},
    },
    {
        "blocked": False,
        "source_type": "completion",
        "content_filter_raw": [],
        "content_filter_results": {
            "protected_material_code": {"detected": False, "filtered": False},
            "protected_material_text": {"detected": False, "filtered": False},
            "defender_for_ai": {
                "detected": False,
                "filtered": False,
                "details": {
                    "evaluation": "unavailable",
                    "evaluationReason": "missing_or_unknown_provider_evaluation_status",
                },
            },
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 395, "check_offset": 0},
    },
]

GPT_6_1_SOL_ENCRYPTED_CONTENT: Final = (
    "gAAAAABrBFQW0YnbNoJmgDOvxmZCrZqZ9o4Cw9BmFcaYOHSqK7L9sDSJ_n5TlaCMHz01XshzAGE4ZvGso8ubRTfZ2qod6t3qNf1bwCpcNt4X2x"
    "VYIwZSTsKwKxuYz6NSLQxaGbO_53scww_-A8hgw-4SXSLIafe0aPxT3nt3S1GOiDvvnRLk1lQ11C5d4PsQDj4nlxfmeulJczftPUOrBGZwhYAo"
    "evQHzFqxoNB-bqBk2OOKBbtsrz1Zte6namYfxOERzGMDbGxT1iTTV4FzswE2nzsaxck2xNMCo08oVYvqjSVLLu7KWYY5G45d9RSv7iEYJR4ClS"
    "m0ng2rBrEbPqPbs7n9zXxMGLBKFOqttPzOicZkmPBhTcd_Jo0hXTBD5EcfnnMQCKkRh34GVJUB4BiX82hnMxOsJ7ZLTk9J6d8kW8ZTEfCPI39F"
    "cTHFaEH73VSa3BURs7AceiF6b8Lk53N1CpeyBTmTLcOCk69Be2TVrT_Fvhne4ENf_Dl7ZgXQoGNgGkavHWhdlZ2exQgA6PfV4XXKiZaNh1N_Lm"
    "hkQcsuByCoNtO48CblpFZ-XBkXJW1MiXrw3tXOogUpZCrKT84FfyR4W0tkYuBn1j3GJRYd37X3XAWno72_e3YGItTjp4hqnpzMkSU9JXwv8C_X"
    "6xgVR_JRxcL8O54DjVfEd0fDZC7txFfAUFK8Jg4Tt8rrje2dod49w1lD4xJonBpF0MjV0uf07dzGzVQZ9K_eqrFbLl6X0nGqLE8tEHdW0ecnkm"
    "_YHnMOQWHXT9prvUGTHPNXYUZaFNSu2ZUqlkW5f3Iei1Va7SsmrviznEp35txO5Oyi4m5QanNy1CoYb_GMkoXJlrsloozu9iDHBuRN_Dh5AxEk"
    "o7Kut_ZgLvj9HZtEnXy0Ny6ilzTOfBUsy21xmHvzWOBLHwXPIDfHt368Mz9VCzpFhtknXcsw05Z0uiIl9Q1fznWpIBhNdcRc-0HLr2idD2itI2"
    "1bMgIJDzgjWpJu3TPWMgVrhlx82ElownJ0dfIcn6GRIgC2tz0O2W75kp7jMbz3A5y_oBsuAZ2bUGowczBw3pyVCgJb11jJCx246i361SlJaDX3"
    "tXFqjpGL1DRxJpOonzUwOouJ7PlMNO2MOpPiLt9PgiYKWEeW2j-MqlzcbjDh67cBYM9bt4VGcznpEs00lSOiZzcgLylae7RitQAOvBDEDgK0Lw"
    "xs0J1u6BSDmSyoUm7nvBH9m-0iCriBhZgWqA-eQ9NMYFjXSlAJqSF_XuI0zFWhLJZGj8CRohnP1PoQFx3gW83ynYTFdqg10IcH0eR3g-G_VGMH"
    "7yKLv1TpxXyj2D0ltNCYFnrbQssbdELrcpdETqUy_ngS2K1OuqKVNT4x3PDISqhUojBYWYJ_RUEyW0eEhTeNvmr2ztpDEX4oZ3RhaYGb7GQ9_r"
    "4dCx9eEdIQU76O2cVopbs-ueSezoqbhToWMQGGyWW6azyqMTXvK6vGo0acMQ19C747CXFuP6kG1bAt_re9KXDXWNmDshIb7s7aqBlDj71dUpj-"
    "Vi9CZbcsdseIPMQCawnBXk9UNDjblefUx15NKlgkkLmWisgSd80Q6nlygbK7aKOYUc72Vkvj_ZNVi1C_KO4UJWzqC3BCiNf10ec785hqur7Fpy"
    "lPqAN9FPk1qHtKFIKMMqqVXXR15_1Q1t7vL4UY90jBICf8CRKTT8Efuv9PAvk6o_F-MXxqkehGPkzSzRkHtHmm_EMx-7Q6BfF3nxH0Fxa63q1C"
    "LgM4KwQlKQcBC38qxl3XSESaPkqIIYT_i-kiSIgInVt3dLY-srWGt36Db7fIXa781sDJkV7D3Tg24uGH3oSeX-MB6Af4HxwCPVkxhIXwsmwmEJ"
    "J8OzEAFdxBMeZ6f-q6c66MPOK6oNue9X2WMHkhOkF58pjo-q_p5ou0Avcy5Cf0ZMUffrIT-Hg1-SFTR9tKNg3YpumNBn0RVtM7MwAgoIC7zvpX"
    "cEvYg5ixMRHDlVzsZeIiLQe7CvFExb49N_k0ww=="
)

GPT_6_1_SOL_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure/gpt-6.1-sol"},
    expected_provider_endpoint="/openai/responses?api-version=2025-04-01-preview",
    expected_provider_headers={"content-type": "application/json", "api-key": "synthetic-azure-key"},
    expected_provider_request=with_leading_system_message(
        {**AZURE_RESPONSES_BRIDGE_REQUEST_CAPTURED, "model": "gpt-6.1-sol", "instructions": MESSAGES_REQUEST["system"]}
    ),
    mock_provider_response={
        **AZURE_RESPONSES_RESPONSE,
        "id": "resp_00faf38051ae216e006b045411623c81908fcc5c2ed599ea4c",
        "created_at": 1795445777,
        "completed_at": 1795445782,
        "content_filters": GPT_6_1_SOL_CONTENT_FILTERS,
        "instructions": None,
        "output": [
            {
                "id": "rs_00faf38051ae216e006b045412fddc819096be5de965d2dd59",
                "type": "reasoning",
                "content": [],
                "encrypted_content": GPT_6_1_SOL_ENCRYPTED_CONTENT,
                "summary": [],
            },
            {
                "id": "msg_00faf38051ae216e006b0454150f0c8190afb4c475593645b4",
                "type": "message",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [],
                        "logprobs": [],
                        "text": "I’ll read `shop/validation.py` first to check how it handles zero, negative, and "
                        "non-integer quantities.",
                    }
                ],
                "phase": "commentary",
                "role": "assistant",
            },
            {
                "id": "fc_00faf38051ae216e006b045415c2388190ba7013616d12dd45",
                "type": "function_call",
                "status": "completed",
                "arguments": '{"path":"shop/validation.py","start_line":1,"end_line":200}',
                "call_id": "call_s7Ti3dCqT4mSu2VTwYP5GZK7",
                "name": "read_file",
            },
        ],
        "usage": {
            "input_tokens": 309,
            "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
            "output_tokens": 113,
            "output_tokens_details": {"reasoning_tokens": 48},
            "total_tokens": 422,
        },
    },
    expected_litellm_response={
        **MESSAGES_BRIDGE_RESPONSE,
        "id": "resp_00faf38051ae216e006b045411623c81908fcc5c2ed599ea4c",
        "model": "azure/gpt-6.1-sol",
        "usage": {"input_tokens": 309, "output_tokens": 113},
        "content": [
            {"type": "redacted_thinking", "data": "litellm_encrypted_reasoning:" + GPT_6_1_SOL_ENCRYPTED_CONTENT},
            {
                "type": "text",
                "text": "I’ll read `shop/validation.py` first to check how it handles zero, negative, and non-integer "
                "quantities.",
            },
            {
                "type": "tool_use",
                "id": "call_s7Ti3dCqT4mSu2VTwYP5GZK7",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 200},
            },
        ],
    },
)

GPT_6_ASTRA_CONTENT_FILTERS: Final[JsonValue] = [
    {
        "blocked": False,
        "source_type": "prompt",
        "content_filter_raw": [],
        "content_filter_results": {
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
            "jailbreak": {"detected": False, "filtered": False},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 575, "check_offset": 0},
    },
    {
        "blocked": False,
        "source_type": "completion",
        "content_filter_raw": [],
        "content_filter_results": {
            "protected_material_code": {"detected": False, "filtered": False},
            "protected_material_text": {"detected": False, "filtered": False},
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 545, "check_offset": 0},
    },
]

GPT_6_ASTRA_ENCRYPTED_CONTENT: Final = (
    "gAAAAABq0CPHdct5jJ3BolLC7QmXutcBsSZ0YzHiI8z2uK07jqwLifVhEROdF12ygdCVRtcrLrHPyHShpVbh41ULxn2L3SyVYLHb"
    "bkFMcwbzfky_kqZdUe_1D-PLxsVyI1KFMPLg0Fb9K-N9u_ElvkFcXXsmAhRQCcB4SE9TMe_5tKBHiZbqvOI112wig7cc57rDbvM0"
    "mEoKyFn3WgprP_ewHeCeP6DSEvVGDEMjUd_TIXAHH7y2Ae3y0WRW7WUag_wAiO7xzAH13mh4S6eKeBTKh62krmYeUH3wETO8BF1W"
    "nkuZ_86lS0zWLBzeLJJnJiXKXVquKatJ6HvO3m6FkPF0tBXhdc8YYtTF1B_WBMECARKcw4n3mPL3R6J2jpHe05Eo7W7uZkcY5E-q"
    "mE_cqUK8YQXTXx-mR339iuAvqSe0N2Rgl9Ey1l7z0MBATIV0c6J4wRav6Di5aAxEEXkgDVk1jF9LZSHomcGjh2B2UWFiAZEELRDD"
    "7ovpP3c7B05h0QvwazXlZnskJf-xYZEHAl2CNZk0iqagFs6EtNrFguM5W2AH6dsuaGjNGmdWM_kt4JqIUeScZLNgMty8qTOHFzd7"
    "tiBpuLkQgcnHzOigWb2vY_8ahy_zfzM2lVL-JQxP9SB7Gq1m49Ln-byC1O_kPyqEFXELhhQ8peXQY5do2R2T-3I0WLOhDhP5rruL"
    "sL66vNHAAMjka6WmjI2goiy-JF_nVCplJd791Wqa3yf7Q7ksfasnSKtjR7-cgTtMcXX7n_5joMnqf4_LsqSq6gHdeKw4VTeT8wGB"
    "Uo3MHLkgi8PnAIphdb3PKgifSjstE_oH4_ZbmlyCsHaFYq2aoy-S85ndlrR_PAHBtU8II-Ud_42EPzS-Etdt5d1Qjjri3KTyPjPO"
    "7fAm8aPFr1k3GbjwASPMQ7cUs7yLhPmI-TCm5U-zgK1pIALviiU2o4IM7kdH0-Dg1eyyZN8hsFGSHaUB7G_tGB0fj0H0GSztH8lt"
    "NjTK_276IOh8Jv5csxjjmlcMOHVBmDCkkE_DlVjvNQtWQS9QBt9jd1gFSzaOhXVkKZJK3vTIaq8JxTvYtgLc8WM5pRHbnQr71TfW"
    "B-eLEYgN-aX5PueKkXGrGauDpKkzVJyNZ6mZ_dVXwl1p5IiNNJ1xzhmZK2GVDFWt0nfOBYyxmCDfIxvQL8YAhXXAi1Hrjal82c68"
    "lw7UBauyMojDOcbH7EDG9KNbVV-kmkhCW3aH0QCIALzHqO_cukXDqnYX-iVNuxWpW5KUAJdg9cfgwX35O246HxDoSpoIYQ1GooqI"
    "WSImYrlNQajPHpJcpxnWeSgKOSYIAYCAr70MouYhUg-lsId7n2pr4gspPf1ZUrBhAG3h4n9qSguKTlpnAYlln_2MzgVVN1cH5sop"
    "vgJJLr20HKS1cfu9lB-CHDF5h74z7q3ydZJljn8dQLBqL3csr0ovOZkTjP21rOjPhdsedg4CLKnylgk5nTewbQz99lKxKPhfYK0-"
    "XxiDdE6aKvobQUoRupGNHv-gMLqJjehMUynaC6XzBwJ63pPNhH3AlCj3zSte0Mj1FkPQQIY2PjhMB49CmXBV8Z9YJv0="
)

GPT_6_ASTRA_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure/gpt-6-astra"},
    expected_provider_endpoint="/openai/responses?api-version=2025-04-01-preview",
    expected_provider_headers={"content-type": "application/json", "api-key": "synthetic-azure-key"},
    expected_provider_request=with_leading_system_message(
        {**AZURE_RESPONSES_BRIDGE_REQUEST_CAPTURED, "model": "gpt-6-astra", "instructions": MESSAGES_REQUEST["system"]}
    ),
    mock_provider_response={
        **AZURE_RESPONSES_RESPONSE,
        "id": "resp_019af305501e4822006ad023c3a50881958c4cf40623699cf8",
        "created_at": 1792025539,
        "completed_at": 1792025543,
        "content_filters": GPT_6_ASTRA_CONTENT_FILTERS,
        "instructions": MESSAGES_REQUEST["system"],
        "model": "gpt-6-astra",
        "output": [
            {
                "id": "rs_019af305501e4822006ad023c49ce4819590da413b9879e06b",
                "type": "reasoning",
                "content": [],
                "encrypted_content": GPT_6_ASTRA_ENCRYPTED_CONTENT,
                "summary": [],
            },
            {
                "id": "msg_019af305501e4822006ad023c5f73c819597a30ebb95c43472",
                "type": "message",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [],
                        "logprobs": [],
                        "text": (
                            "I’ll read `shop/validation.py` first to check how it handles zero, negative "
                            "values, and non-integer quantities.\n"
                        ),
                    }
                ],
                "phase": "commentary",
                "role": "assistant",
            },
            {
                "id": "fc_019af305501e4822006ad023c65c408195b9fa8c35e75b1ebd",
                "type": "function_call",
                "status": "completed",
                "arguments": '{"path":"shop/validation.py","start_line":1,"end_line":200}',
                "call_id": "call_zAt0ZCuKW07iCDDK2RlX7lAX",
                "name": "read_file",
            },
        ],
        "usage": {
            "input_tokens": 309,
            "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
            "output_tokens": 138,
            "output_tokens_details": {"reasoning_tokens": 72},
            "total_tokens": 447,
        },
    },
    expected_litellm_response={
        **MESSAGES_BRIDGE_RESPONSE,
        "id": "resp_019af305501e4822006ad023c3a50881958c4cf40623699cf8",
        "model": "azure/gpt-6-astra",
        "usage": {"input_tokens": 309, "output_tokens": 138},
        "content": [
            {
                "type": "redacted_thinking",
                "data": "litellm_encrypted_reasoning:" + GPT_6_ASTRA_ENCRYPTED_CONTENT,
            },
            {
                "type": "text",
                "text": (
                    "I’ll read `shop/validation.py` first to check how it handles zero, negative "
                    "values, and non-integer quantities.\n"
                ),
            },
            {
                "type": "tool_use",
                "id": "call_zAt0ZCuKW07iCDDK2RlX7lAX",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 200},
            },
        ],
    },
)

GPT_5_6_TERRA_CONTENT_FILTERS: Final[JsonValue] = [
    {
        "blocked": False,
        "source_type": "prompt",
        "content_filter_raw": [],
        "content_filter_results": {
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
            "jailbreak": {"detected": False, "filtered": False},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 575, "check_offset": 0},
    },
    {
        "blocked": False,
        "source_type": "completion",
        "content_filter_raw": [],
        "content_filter_results": {
            "protected_material_code": {"detected": False, "filtered": False},
            "protected_material_text": {"detected": False, "filtered": False},
            "hate": {"filtered": False, "severity": "safe"},
            "sexual": {"filtered": False, "severity": "safe"},
            "violence": {"filtered": False, "severity": "safe"},
            "self_harm": {"filtered": False, "severity": "safe"},
        },
        "content_filter_offsets": {"start_offset": 0, "end_offset": 313, "check_offset": 0},
    },
]

GPT_5_6_TERRA_ENCRYPTED_CONTENT: Final = (
    "gAAAAABq0CPQDJzIdOV-2rO0aGYCUhKcJifPRv4ZkBaIrKZEARo0rk8CqAe8IV0c2kyBwOFe4M70GMM-HrR1L3hIUxan9dcDB5_S"
    "7e45yDaxFMiKpbr20izrXNktdwBQfvYOKoMMd07fslVRR-GHOEtz8JvU98v581sxXgVTxNAWGSl_Kb22g2Fds02t1-1g2hT304vs"
    "i1sBxbA6P2b-NFNQ8N3NEfX6FoWi7UF0nH69-Dg3sCMb4dpZ0gGZaZSHwvzXXHESEuiMv1nJSX18tfrFIt29gmw3Mq3sUxZ3eALk"
    "PZ54yDUlfYXl6sm2MHXT2xn3l5x6jlG4X8hEqgdfHI76otxmfsXvgtbXCADCes87f00bkWatqWgq27oluRYsY02xDMhtrT4h4C4s"
    "PIpV7PA9tdhS6Lo3znsQiOEQvMqnSS3dH1NKnZsAiyjNwVZVZa0opIzI5fpNCGjBmMv_4hB3jBRgenG-Ku75OcwPp6HXMej9Mcvp"
    "LIKtXb8FMKS5wqiZzYBLp-F25hzOHI0QVl0pGFL5ya9mWU4hkQYeu6HuH6ZjSujzyy-8ZmlBjnRZSQp8mN4t34u2ofk4RtyuZKJk"
    "gjJfN2m5MxBTT3AccMalmbiEa7lJv7GV9kLcqR0GT2Rzd6UMX6qPG92VdfjIgCj1Rzh1IWrJvMloKkMj5qB3nN2dABqfCtjBleSt"
    "NoTjO2VDensXf11ceG9-KKWeCjfrG0ONgTVXPjTTUPHR0BxtoixnRxIYBZFb8sKdYAPI_QINjby2SVhhQH7UtookBf7N7OqmIJKb"
    "zR4CLshKnvthH4fJQAZdsfoEPR9I943uBpZi4HnF8mQPF61Aiw9B3bh3USBc9_Oh2rJL044B6qYVD3QKKGydzcplRxQWA31m-4Zn"
    "9eVxn-xOtx4Tvpdh6BhlFPKX9p2W0mSnb7kjpzX51Ec0J2AsTNUOonaaMFt82MJDELTGcAb3tsAkPzzNK0M_zjQ43CCH5Cu1yV2W"
    "hbUzxCu4UM0spAIuzpAZv6JGmW1wF4RtAgLfJjc2LxoxcS9MJbLOUPAYdRlwBTj_IL9PIDeNlGVRgVQYL-9xnNKiWD8Iyu2vj8Ao"
    "slM41wVTEXvOAYyEs25Eyo9ia2km8909d42DjFi2_ngA5ofZI89KQHtCzGwfCf_VTLbpMmrOB4NDFVTUYQlAMBvuSsXLXJJp0QPl"
    "n2UBHhZ3erIcQ1D990SFRdx1uY47-E2FnCCPljyhJrWHnFxTlGbuEY4i5vPOweqYzj-uBbLVeDbcfjCLjSLFgM4Fa5Zg"
)

GPT_5_6_TERRA_TEST_CASE: Final = TranslationTestCase(
    scenario="basic",
    litellm_endpoint="/v1/messages",
    litellm_request={**MESSAGES_REQUEST, "model": "azure/gpt-5.6-terra"},
    expected_provider_endpoint="/openai/responses?api-version=2025-04-01-preview",
    expected_provider_headers={"content-type": "application/json", "api-key": "synthetic-azure-key"},
    expected_provider_request=with_leading_system_message(
        {
            **AZURE_RESPONSES_BRIDGE_REQUEST_CAPTURED,
            "model": "gpt-5.6-terra",
            "instructions": MESSAGES_REQUEST["system"],
        }
    ),
    mock_provider_response={
        **AZURE_RESPONSES_RESPONSE,
        "id": "resp_0d178c5d2401a624006ad023cf1c588194ab41d5803ed29401",
        "created_at": 1792025551,
        "completed_at": 1792025552,
        "content_filters": GPT_5_6_TERRA_CONTENT_FILTERS,
        "instructions": MESSAGES_REQUEST["system"],
        "model": "gpt-5.6-terra",
        "output": [
            {
                "id": "rs_0d178c5d2401a624006ad023cfe304819486bdf040ec55eab7",
                "type": "reasoning",
                "content": [],
                "encrypted_content": GPT_5_6_TERRA_ENCRYPTED_CONTENT,
                "summary": [],
            },
            {
                "id": "msg_0d178c5d2401a624006ad023d011388194a221b5ec1cb6e8bd",
                "type": "message",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [],
                        "logprobs": [],
                        "text": (
                            "I need `shop/validation.py` next to verify the current behavior for zero, "
                            "negative, and non-integer quantities before reviewing the corresponding tests."
                        ),
                    }
                ],
                "phase": "commentary",
                "role": "assistant",
            },
            {
                "id": "fc_0d178c5d2401a624006ad023d04f708194bb3ccd55f7afb1d0",
                "type": "function_call",
                "status": "completed",
                "arguments": '{"path":"shop/validation.py","start_line":1,"end_line":200}',
                "call_id": "call_xFsX3SKb9MppLeAL2L0aGZ8J",
                "name": "read_file",
            },
        ],
        "usage": {
            "input_tokens": 309,
            "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
            "output_tokens": 92,
            "output_tokens_details": {"reasoning_tokens": 22},
            "total_tokens": 401,
        },
    },
    expected_litellm_response={
        **MESSAGES_BRIDGE_RESPONSE,
        "id": "resp_0d178c5d2401a624006ad023cf1c588194ab41d5803ed29401",
        "model": "azure/gpt-5.6-terra",
        "usage": {"input_tokens": 309, "output_tokens": 92},
        "content": [
            {
                "type": "redacted_thinking",
                "data": "litellm_encrypted_reasoning:" + GPT_5_6_TERRA_ENCRYPTED_CONTENT,
            },
            {
                "type": "text",
                "text": (
                    "I need `shop/validation.py` next to verify the current behavior for zero, "
                    "negative, and non-integer quantities before reviewing the corresponding tests."
                ),
            },
            {
                "type": "tool_use",
                "id": "call_xFsX3SKb9MppLeAL2L0aGZ8J",
                "name": "read_file",
                "input": {"path": "shop/validation.py", "start_line": 1, "end_line": 200},
            },
        ],
    },
)
