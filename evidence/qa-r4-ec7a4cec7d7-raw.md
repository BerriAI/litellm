# /qa round 4 raw output, PR 58679

Each leg ran on the GCP VM with 2 uvicorn workers per proxy, its own Postgres database and Redis cache, real OpenAI calls.
Before is the merge base 02108437a48, After is ec7a4cec7d70869d92bd6931c615627bc8e2f0b7. Rig virtual keys and the rig master key are masked.
Case drivers print their command line first ($ ...). cases.py, cases2.py, and burst.py are unchanged from round 3 (qa-cases.py, qa-cases2.py, qa-burst.py on this branch).

## unset mode, OTel default logger, admin custom callback

### Before, merge base 02108437a48 (b4-unset)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "otel", "custom_cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21607}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cases
```text
[chat_nolog] {"status": 200, "answer": "rqdgdbbotxmyp l", "response_id": "chatcmpl-EvFI7cQHMnGC44Kx3jcuZnoQmv7S2", "call_id": "c4f98249-b285-4627-b71c-1ebd1bd3c2c7", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mo
[chat_nolog_stream] {"status": 200, "answer": "rqfeoxphogumcr"}
[responses_nolog_stream] {"status": 200, "answer": "rqlcseilwwcwyx", "response_id": "resp_XpV98mVghaqCKb9BjuJicjeJKbFm3z71SLKm2v_Ld8ijq2uoZxcZ56GeoApa6RJ7IEDJ8073mn1Ea6vIceIOL78CkGqTTw3vvG29t2bx7zet6aTYbyXxHfQWUX3iuOon8fQfM8godL8WsGyisyZmPkD2o6Q5HT4Cq8o18nJ8WUOmhWDRNiSy3091oPhQuDP00lb1isbHDCJFUPyxkVVfHSKZDJp4cUW9VwAMX_q8IZAEQKYhUpna9W9kbTD5Jy3Xu6VgrdmQwleS3xlptH3ozr2_4dPOOLwALuvjkvaTzPbi7tQTMmR1txPh8pFa5bFpGvDwmyyJH1OoEii
[messages_nolog_stream] {"status": 200, "answer": "rqjqnqgshedoox", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 44, "output_tokens": 12, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqprqvvbnwsrtu\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqprqvvbnwsrtu\\\"}\"]", "call_id": "c48cbfd8-3550-4695-9766-ea04d495f0d0", "tool_desc_marker": "tde662873975e6447b994821ce2600012c"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqlhhzvoefgvui\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqlhhzvoefgvui\\\"}\"]", "call_id": "b01fcc32-60c4-47ed-80e4-86627a74eed0", "tool_desc_marker": "tde662873975e6447b994821ce2600012c"}
[team_key_nolog] {"status": 200, "answer": "rqabhbpkpfqcuq", "response_id": "chatcmpl-EvFIDSy6PbUrelyof0Vyi6kHwRsMC", "call_id": "ca428198-59bc-4565-be17-324e30f79b08", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rquyupwbpmjwvo", "response_id": "chatcmpl-EvFIEhbXxArN3B0q2IMq3spF7N87s", "call_id": "8aea2249-5dc4-481d-9bdb-7ac0ef46e763", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rquyupwbpmjwvo", "response_id": "chatcmpl-EvFIHUb1xcbrRDGCQXWu0njc8S7n6", "call_id": "1c355f45-5a6a-4eac-a7bd-f9806ec8c2f0", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rquyupwbpmjwvo", "response_id": "chatcmpl-EvFIIex6XfKBQy4x6YYoHU6oZO5nJ", "call_id": "ea37405f-85ee-4bdc-97f6-357c8a6df3de", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rqmeesymaglexc", "response_id": "chatcmpl-EvFIJIlA99tCfuHP0cATK1BARjY2x", "call_id": "0ef93ab7-4e09-45e5-b95d-d024e4a4ea02", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rqmeesymaglexc", "response_id": "chatcmpl-EvFIMXbHS6BLkaS20TAwP1d9Sstth", "call_id": "38d012e3-4df8-4ea3-937f-633169df3ce4", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[followup_native_nolog] {"status": [200, 200], "answer": "rqqxpotardzrel", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 200], "answer": "rqvfsi ptvuplyb", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": false}
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqnkakgwyhfrfh", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | False | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | False | False | ['True']
chat_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
responses_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
messages_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.0002415 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_miss | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_hit_after_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.325e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.025e-05 | True | True | True | 1 | True | True | False | ['None']
cache_nolog_hit_after_plain | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
followup_native_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_nolog | [200, 200] | False | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | False | False | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvFI7cQHMnGC44Kx3jcuZnoQmv7S2", "spend": 8.325e-05, "call_id": "c4f98249-b285-4627-b71c-1ebd1bd3c2c7", "spend_request_ids": ["chatcmpl-EvFI7cQHMnGC44Kx3jcuZnoQmv7S2"]}
chat_nolog_stream {"spend": 8.025e-05, "spend_request_ids": ["chatcmpl-EvFI8XOzb6O5O4Cy10hT4b5xcS8wZ"]}
responses_nolog_stream {"response_id": "resp_XpV98mVghaqCKb9BjuJicjeJKbFm3z71SLKm2v_Ld8ijq2uoZxcZ56GeoApa6RJ7IEDJ8073mn1Ea6vIceIOL78CkGqTTw3vvG29t2bx7zet6aTYbyXxHfQWUX3iuOon8fQfM8godL8WsGyisyZmPkD2o6Q5HT4Cq8o18nJ8WUOmhWDRNiSy3091oPhQuDP00lb1isbHDCJFUPyxkVVfHSKZDJp4cUW9VwAMX_q8IZAEQKYhUpna9W9kbTD5Jy3Xu6VgrdmQwleS3xlptH3ozr2_4dPOOLwALuvjkvaTzPbi7tQTMmR1txPh8pFa5bFpGvDwmyyJH1OoEiiFUh48_1dOC-CE9aGuqyRkLT9b4OjkbEQ_5oqEnwrhOURZAcobTuzm1nunuqHiGgso1EXGb1AI8HhvwABLfeGuPWGUA_2vXUaB6qSwGpFoAIeMQlOobgPi89rDDfslGLKY1-BR5yHUREnk_37X7cRJbgr0GkYDlkr2TOOfBSYLR50kk2ldkU-FzGGf2kW6VRBB_SqJcULmy5NZua8=", "spend": 9.15e-05, "spend_reque
messages_nolog_stream {"spend": 8.7e-05, "spend_request_ids": ["msg_6123c052-8237-4e38-a9b5-914ce7ad0a5f"]}
tool_call_nolog {"sink_tool_desc": false, "spend": 0.00024375, "call_id": "c48cbfd8-3550-4695-9766-ea04d495f0d0", "spend_request_ids": ["chatcmpl-EvFIBY8d5C9F5OYz7JB0Bf0lYLr1D"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.0002415, "call_id": "b01fcc32-60c4-47ed-80e4-86627a74eed0", "spend_request_ids": ["chatcmpl-EvFIC351jcUwi6lQrsFGlXXFXLDa3"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvFIDSy6PbUrelyof0Vyi6kHwRsMC", "team_spend": 8.400000000000001e-05, "spend": 8.4e-05, "call_id": "ca428198-59bc-4565-be17-324e30f79b08", "spend_request_ids": ["chatcmpl-EvFIDSy6PbUrelyof0Vyi6kHwRsMC"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvFIEhbXxArN3B0q2IMq3spF7N87s", "spend": 8.325e-05, "call_id": "8aea2249-5dc4-481d-9bdb-7ac0ef46e763", "spend_request_ids": ["chatcmpl-EvFIEhbXxArN3B0q2IMq3spF7N87s"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFIHUb1xcbrRDGCQXWu0njc8S7n6", "spend": 8.325e-05, "call_id": "1c355f45-5a6a-4eac-a7bd-f9806ec8c2f0", "spend_request_ids": ["chatcmpl-EvFIHUb1xcbrRDGCQXWu0njc8S7n6"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFIIex6XfKBQy4x6YYoHU6oZO5nJ", "spend": 8.325e-05, "call_id": "ea37405f-85ee-4bdc-97f6-357c8a6df3de", "spend_request_ids": ["chatcmpl-EvFIIex6XfKBQy4x6YYoHU6oZO5nJ"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvFIJIlA99tCfuHP0cATK1BARjY2x", "spend": 8.025e-05, "call_id": "0ef93ab7-4e09-45e5-b95d-d024e4a4ea02", "spend_request_ids": ["chatcmpl-EvFIJIlA99tCfuHP0cATK1BARjY2x"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvFIMXbHS6BLkaS20TAwP1d9Sstth", "spend": 8.025e-05, "call_id": "38d012e3-4df8-4ea3-937f-633169df3ce4", "spend_request_ids": ["chatcmpl-EvFIMXbHS6BLkaS20TAwP1d9Sstth"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0001575, "spend_request_ids": ["resp_HOdkNRPqLrP66VdpW-WzgF3vEeBwfdd4LoZBXyeLAFoTRX5WpLUNwiGEbZOYRss8m8kKI3QGasK2CrWHexl7MCpjrRFqf38KQ8xNyNU73f8-kC6h_e541Lf7o6vfXqmNOtu05iFDPw_9PdsRZOdDfXBTDjMYik-EkcMGHulKl-Hv7hCt5mOM_biaiFB2d5gzFT3fUvBO0b_lX7nLaevMxOldLMDZ5Q8yU110r1YgDBgi4sGcA229UkALIMr_DXy2dqKKg9239evUt82zL594E-rBOtIFdgeZL-tzMSovj8DdbbgqENEdHhdfsg74pbrQJygrEozOy1swD2SJJBvkn_63i-DEfuHfX9k_QAl2GLbIqAt85FddTNUi1iYwt8JXsrl_PGWTpSTiGdg-g5eIvJeNFeLAgheGu4rlLpA7O9b2SXqLeJAllvHtueAFVMcnwGRPwXYn0fRJ7eTOy0KSJXrRfrSiHE5O8HvP-2jAXR9B-rMB-7VX9snOUj
followup_chat_route_nolog {"turn2_recalled": false, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvFIftqcehIvQFGPGIzpAy2btEZEZ", "chatcmpl-EvFIXY9ozNYkaR7rrybU8h8T4U535"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvFIpuYImb8nK6Llj3zhobGG5V0Ex", "chatcmpl-EvFIgy3ocOi0fw31UJqmvPNch2fOU"]}
```

#### cases2
```text
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-b4-unset-cache_seq_a-85918c", "key": "sk-<rig virtual key>", "prompt_marker": "pmc8e243d768234ce29183294a45ac5bb1", "answer_marker": "rqmjffyrrkjgra", "status": 200, "answer": "rqmjffyrrkjgra", "response_id": "chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K"
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-b4-unset-cache_seq_a-85918c", "key": "sk-<rig virtual key>", "prompt_marker": "pmc8e243d768234ce29183294a45ac5bb1", "answer_marker": "rqmjffyrrkjgra", "status": 200, "answer": "rqmjffyrrkjgra", "response_id": "chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K",
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-b4-unset-cache_seq_a-85918c", "key": "sk-<rig virtual key>", "prompt_marker": "pmc8e243d768234ce29183294a45ac5bb1", "answer_marker": "rqmjffyrrkjgra", "status": 200, "answer": "rqmjffyrrkjgra", "response_id": "chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K",
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-b4-unset-cache_seq_b-904a6c", "key": "sk-<rig virtual key>", "prompt_marker": "pm684d60a4219742b7bd2f24508d20e723", "answer_marker": "rqpilfdeuqgpzo", "status": 200, "answer": "rqpilfdeuqgpzo", "response_id": "chatcmpl-EvFJVByA2j182r9zlNrDsEqljIdcH"
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-b4-unset-cache_seq_b-904a6c", "key": "sk-<rig virtual key>", "prompt_marker": "pm684d60a4219742b7bd2f24508d20e723", "answer_marker": "rqpilfdeuqgpzo", "status": 200, "answer": "rqpilfdeuqgpzo", "response_id": "chatcmpl-EvFJVByA2j182r9zlNrDsEqljIdcH",
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-b4-unset-followup_chat_route_header-737780", "key": "sk-<rig virtual key>", "prompt_marker": "pmfaf8501c91ba4e96ba1e7d6c7d6618d6", "answer_marker": "rqrtfqkckkcrfa", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_w46gTspVFPPXmDzKM4w4H0rPs7W8dtf4TzcV795ShZXzTUJ
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | True | chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K | False | 0 | False | False | False | []
cache_a2_nolog_hit | 200 | True | chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K | True | 0 | False | False | False | []
cache_a3_plain_hit | 200 | True | chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K | True | 1 | True | True | False | [True]
cache_b1_plain_miss | 200 | True | chatcmpl-EvFJVByA2j182r9zlNrDsEqljIdcH | False | 1 | True | True | False | [None]
cache_b2_nolog_hit | 200 | True | chatcmpl-EvFJVByA2j182r9zlNrDsEqljIdcH | True | 0 | False | False | False | []
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-b4-unset-cache_seq_a-85918c [{"request_id": "chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K_cache_hit1797312263.1752899", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvFJLYRE87NGA9de5dXJBllSg0w1K_cache_hit1797312266.2372677", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": null}]
spend rows for qa2-b4-unset-cache_seq_b-904a6c [{"request_id": "chatcmpl-EvFJVByA2j182r9zlNrDsEqljIdcH", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvFJVByA2j182r9zlNrDsEqljIdcH_cache_hit1797312272.960665", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}]
spend rows for qa2-b4-unset-followup_chat_route_header-737780 [{"request_id": "chatcmpl-EvFJc9YZYfJOkNbzGIZGkUGakUeby", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "fd27f8b7-af5b-49ca-9feb-58727d3ff8bb", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_w46gTspVFPPXmDzKM4w4H0rPs7W8dtf4TzcV795ShZXzTUJGYtXwzyv3NgNbK8c5qcbuOeO9dMxF3sCbKR6FqAm6IprSWD744E5uTr7WC2X7-qa6WBe5lkJtgzxHO
```

#### cb_cases
```text
[chat_nolog] {"case": "chat_nolog", "call_id": "3cc116e8-6830-4ce0-a8ce-ee1c835255da", "p": "pm5dd61140c1bd4161b987877461f02bb7", "u": "rqtlpqoesktrvj", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "9ed2d6c8-6828-4e7e-bdf7-3b5b779548af", "p": "pme7b2ba7375924f2887442570a7588d94", "u": "rqxjyanxgvuvhn", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "10557a73-65ec-4d4f-81db-4a5dbde65750", "p": "pme3ae3806106b4758b83a25cb81d1be22", "u": "rqcwrzdlhweybp", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "fa72537e-860d-4bde-a2ce-234e378624f4", "p": "pmde308d9615f54e3399b2e1f3ec30bce9", "u": "rqrmdkjhhfzxnl", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "91208da4-2bd8-4a44-a1ad-175d00e50121", "p": "pm8d6021b2822c41f8ba18d9b1f7d45169", "u": "rqymdsuydjvuyz", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "19f28f25-2859-4bc5-88e9-02f4d567f99e", "p": "pm418d9cfd09994f56a450295d36bfb2a3", "u": "rqyzcfhyjqrqxq", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "8379524e-8895-4f0d-a42c-8ee769ad8e88", "p": "pmae2c10954d334a8196d6f1e3cf65282d", "u": "rqzromripmgjkh", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "df119f6e-c839-4ef8-bb89-f3f8d9fc420e", "p": "pmee73189378194e348a4eb6b457cd79cf", "u": "rqbonlwdcciaug", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "ea95cf36-0a50-4b63-8cd2-9395d6d5b7a7", "p": "pmec16aec3e4094f9e9e019015c90aac88", "u": "rqjuervghilcet", "status": 200, "answer_ok": false}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "8d248b85-15bc-456f-b57e-cae18235cfb4", "p": "pm67154059e9f84c82886cf7a1c755fb75", "u": "rqinabttfyfypk", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "becd2d8b-8ffd-48d7-a8fe-7024e9f298ef", "p": "pmec37fbdbfd4147669e6c9a6ae8b52a21", "u": "rqoatluuicngbf", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "405f437f-06a0-475a-a630-a697c3df8406", "p": "pmb59e96d837d94879b2fcdff533121fbb", "u": "rqpxzzrpjkdhzq", "status": 200, "answer_ok": true}
[messages_plain] {"case": "messages_plain", "call_id": "b3b4af49-721c-4283-b626-b3e11e21734f", "p": "pm90e4824ee30c483dbde00694afa56bbe", "u": "rqxtnsursknbwx", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | complete_input_dict_keys | original_response | response_obj_type | tokens | cost
chat_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_provider_400 | 400 | None | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction | 200 | False | 1 | ['success'] | ['additional_args'] | [] | [['messages', 'model']] | ['<str, 692 chars>'] | ['ModelResponse'] | [55] | [7.875e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | [[]] | ['<str, 2574 chars>'] | ['ModelResponse'] | [58] | [8.85e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [['messages', 'model']] | ['<str, 692 chars>'] | ['ModelResponse'] | [59] | [8.55e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [[]] | ['<str, 2575 chars>'] | ['ResponsesAPIResponse'] | [59] | [9.3e-05]
messages_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['<5 keys incl. input,model>'] | [None] | ['ModelResponse'] | [53] | [8.1e-05]
```

### After, ec7a4cec7d7 (h4-unset)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "otel", "custom_cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21608}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cases
```text
[chat_nolog] {"status": 200, "answer": "rqnmjelbsijibp", "response_id": "chatcmpl-EvFI7sDNyNWH81HwewkbcOT7oSTjc", "call_id": "d481b343-83f0-4940-a213-42c06565eb24", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[chat_nolog_stream] {"status": 200, "answer": "rqlbzypizlmeis"}
[responses_nolog_stream] {"status": 200, "answer": "rqzuxcbvtlsdpi", "response_id": "resp_brhUCpmxVg2KUhEXxXd0udAitnET0bc3EW_Fthhhbvhfg6XuN1BalTN8fT4Dy9WxIhsmAyLqNGaqNu9MSAspSGeN5k4muU12h8OZtbIdTQDIwXHVFOyJNFR8n3HYtSn6QEJTx4wcjwlxxILJz5lLyJSuphBCDddh0x4wyWhacDQ0hY9cEkYY7ilwvstes7MoY0NjsdMOPIC4NWG6foh2jYURaBoyuJUu_4Jp6-q3rGovafYH_yHpGaDkAS4660hMpNgG-lcmiw5jWG4ovedI_RcZcAQW_b2BO7afsbrYisU7QVfg-1LkWcFywfHA-D2Dl3qh6TbGAI-Tl2h
[messages_nolog_stream] {"status": 200, "answer": "rqnejrhgzqmqkx", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 51, "output_tokens": 11, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqhhdrefptflva\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqhhdrefptflva\\\"}\"]", "call_id": "e11c01d3-08f4-4db4-a002-741769a51e9d", "tool_desc_marker": "td2fdc392c492148b5b3bd32e8f1aec438"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqmquqdqgpclww\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqmquqdqgpclww\\\"}\"]", "call_id": "6b582a61-d625-4656-ba5d-c2f54e6ded8e", "tool_desc_marker": "td2fdc392c492148b5b3bd32e8f1aec438"}
[team_key_nolog] {"status": 200, "answer": "rqecebzmkfgqck", "response_id": "chatcmpl-EvFIDcerV2Xu4dfKmH9cDl8rFyanm", "call_id": "fa16769d-5d25-4e4c-ac3b-65d448b1ee8d", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rqwqfuyeanhphl", "response_id": "chatcmpl-EvFIEz65ZiCO1oAXq8wiVVSeNN7zL", "call_id": "54b945db-0afd-498b-b3d1-118bf69c7291", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rqwqfuyeanhphl", "response_id": "chatcmpl-EvFIHsIkgeaKooHLQNrOx6X5rIKWu", "call_id": "16d8542e-9f57-42de-bc60-a30aa39fd495", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rqwqfuyeanhphl", "response_id": "chatcmpl-EvFIImQTKLIFq6BW0wPc3iqGOvh5J", "call_id": "b9aafedb-5db4-454b-8cc0-c2361ee73931", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rqqybwqhvffqag", "response_id": "chatcmpl-EvFIJqX6fVe4zTNFpuFtHCSDfY923", "call_id": "dca471a9-c59b-4c4f-a2b5-ca5c21741373", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rqqybwqhvffqag", "response_id": "chatcmpl-EvFIMgjECMcAwDLA1GQff9precRG1", "call_id": "a1391b95-0dec-4986-91fd-f32e85d6b5b4", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[followup_native_nolog] {"status": [200, 200], "answer": "rqilcfotynhbym", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 200], "answer": "rqstoeupfibfin", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqjurgwminxolq", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
chat_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
responses_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
messages_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.00024675 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_miss | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_hit_after_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.325e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.925e-05 | True | True | True | 1 | True | True | False | ['None']
cache_nolog_hit_after_plain | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
followup_native_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvFI7sDNyNWH81HwewkbcOT7oSTjc", "spend": 7.875e-05, "call_id": "d481b343-83f0-4940-a213-42c06565eb24", "spend_request_ids": ["chatcmpl-EvFI7sDNyNWH81HwewkbcOT7oSTjc"]}
chat_nolog_stream {"spend": 8.325e-05, "spend_request_ids": ["chatcmpl-EvFI8Togao7e2JQuU3VxufC07RynF"]}
responses_nolog_stream {"response_id": "resp_brhUCpmxVg2KUhEXxXd0udAitnET0bc3EW_Fthhhbvhfg6XuN1BalTN8fT4Dy9WxIhsmAyLqNGaqNu9MSAspSGeN5k4muU12h8OZtbIdTQDIwXHVFOyJNFR8n3HYtSn6QEJTx4wcjwlxxILJz5lLyJSuphBCDddh0x4wyWhacDQ0hY9cEkYY7ilwvstes7MoY0NjsdMOPIC4NWG6foh2jYURaBoyuJUu_4Jp6-q3rGovafYH_yHpGaDkAS4660hMpNgG-lcmiw5jWG4ovedI_RcZcAQW_b2BO7afsbrYisU7QVfg-1LkWcFywfHA-D2Dl3qh6TbGAI-Tl2hPw1bg-oy1OllunTVlRuSfQmMSPvJSG8Vj1gOkrBvq8KS7buUaDs4cOupEkv43-vm_g9bYrbawTFv92V0wfbaf3BUIiVYNbeDc3u7Aj_cMA2v8RI7ocBQOkPR-DotAPQyfRUH8A2_nzPCQCoSgLMD27rwxkubO_1-D7KsrBQi3wbKDeCFBTO7tXrzDuhM0tG3bc3EEWnMtYqeousU=", "spend": 8.4e-05, "spend_reques
messages_nolog_stream {"spend": 8.775e-05, "spend_request_ids": ["msg_cec7a8f3-6b68-4550-ba28-89f82c20b297"]}
tool_call_nolog {"sink_tool_desc": false, "spend": 0.00024075, "call_id": "e11c01d3-08f4-4db4-a002-741769a51e9d", "spend_request_ids": ["chatcmpl-EvFIBODoEi60qeJ3ZdiHsyuFq9UXh"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.00024675, "call_id": "6b582a61-d625-4656-ba5d-c2f54e6ded8e", "spend_request_ids": ["chatcmpl-EvFIC18fhOki45SWghomLBplbWQ7o"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvFIDcerV2Xu4dfKmH9cDl8rFyanm", "team_spend": 8.25e-05, "spend": 8.25e-05, "call_id": "fa16769d-5d25-4e4c-ac3b-65d448b1ee8d", "spend_request_ids": ["chatcmpl-EvFIDcerV2Xu4dfKmH9cDl8rFyanm"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvFIEz65ZiCO1oAXq8wiVVSeNN7zL", "spend": 8.325e-05, "call_id": "54b945db-0afd-498b-b3d1-118bf69c7291", "spend_request_ids": ["chatcmpl-EvFIEz65ZiCO1oAXq8wiVVSeNN7zL"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFIHsIkgeaKooHLQNrOx6X5rIKWu", "spend": 8.775e-05, "call_id": "16d8542e-9f57-42de-bc60-a30aa39fd495", "spend_request_ids": ["chatcmpl-EvFIHsIkgeaKooHLQNrOx6X5rIKWu"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFIImQTKLIFq6BW0wPc3iqGOvh5J", "spend": 8.325e-05, "call_id": "b9aafedb-5db4-454b-8cc0-c2361ee73931", "spend_request_ids": ["chatcmpl-EvFIImQTKLIFq6BW0wPc3iqGOvh5J"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvFIJqX6fVe4zTNFpuFtHCSDfY923", "spend": 8.925e-05, "call_id": "dca471a9-c59b-4c4f-a2b5-ca5c21741373", "spend_request_ids": ["chatcmpl-EvFIJqX6fVe4zTNFpuFtHCSDfY923"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvFIMgjECMcAwDLA1GQff9precRG1", "spend": 8.925e-05, "call_id": "a1391b95-0dec-4986-91fd-f32e85d6b5b4", "spend_request_ids": ["chatcmpl-EvFIMgjECMcAwDLA1GQff9precRG1"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.000168, "spend_request_ids": ["resp_u8-lV9LPrjlBdLeFI-kRNqLRE8mh-r5HVbsyRHAXUvlmiIFLqNZKm16JC0RjXoV0krnekcARtvXm9jIEJvxXwOwzu6x4mHaAseb2iosmj-QHNJztPpNmpw9l5E9hezZkQpkikvMgcVEQah3ttwANVrX-7zWYAjI9XqSHugWaMPTTiwGNvk7l0o-1gPuGMipnuqMsObxLA9Zbcem4Ikmee25B695VfOP140Z7zgg8bKcPnZ_rng7WG-baQP5KLOW3JH85Mo9sXOB96ObuqzP0XmGtxeoFEU8tLsA7LRM3zSCpYnab9BDuwqYqONe9LaMBX1EtMob9Ze1xwiTuQEmnJ-0R6Nbj5EjFYYWVgitGW9CaKSm0ElRVPHlA3yy8hVq4JCGomfYOSqNWij4ovr1U3fFVTUo1G5H_lTd4oqixodwNNBAdHFWUElKgx_ERDNUIJdLNLa1v8yovDnczQ3Y95K9FrH23DtXy-JGg5Sdfy9buIKOYxUM1MOLm7bX
followup_chat_route_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvFIgZXlFVY2GbPFz04XFu8bQ7Zrm", "chatcmpl-EvFIXzXnUzaBkUbhvPE3Z35YwB5NN"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvFIppoNOxce3dvjNBMTHyF69deTQ", "chatcmpl-EvFIgluhpKKu8mfXUgn9v6hhp6is0"]}
```

#### cases2
```text
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-h4-unset-cache_seq_a-c89f5b", "key": "sk-<rig virtual key>", "prompt_marker": "pm68ed0cfc96814ca38f2265036bfc423c", "answer_marker": "rqghoxrloofsgk", "status": 200, "answer": "rqghoxroloofsgk", "response_id": "chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-h4-unset-cache_seq_a-c89f5b", "key": "sk-<rig virtual key>", "prompt_marker": "pm68ed0cfc96814ca38f2265036bfc423c", "answer_marker": "rqghoxrloofsgk", "status": 200, "answer": "rqghoxroloofsgk", "response_id": "chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO"
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-h4-unset-cache_seq_a-c89f5b", "key": "sk-<rig virtual key>", "prompt_marker": "pm68ed0cfc96814ca38f2265036bfc423c", "answer_marker": "rqghoxrloofsgk", "status": 200, "answer": "rqghoxroloofsgk", "response_id": "chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO"
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-h4-unset-cache_seq_b-ddf692", "key": "sk-<rig virtual key>", "prompt_marker": "pm34c929899ebb4671a2ec17bab3a8f622", "answer_marker": "rqwjvvfpkgmhpd", "status": 200, "answer": "rqwjvvfpkgmhpd", "response_id": "chatcmpl-EvFJVF4AdMgb0LsrW0FdUmx7IjIzI"
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-h4-unset-cache_seq_b-ddf692", "key": "sk-<rig virtual key>", "prompt_marker": "pm34c929899ebb4671a2ec17bab3a8f622", "answer_marker": "rqwjvvfpkgmhpd", "status": 200, "answer": "rqwjvvfpkgmhpd", "response_id": "chatcmpl-EvFJVF4AdMgb0LsrW0FdUmx7IjIzI",
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-h4-unset-followup_chat_route_header-0b65ec", "key": "sk-<rig virtual key>", "prompt_marker": "pm53b457b8ff924070ad94d6f6888abf02", "answer_marker": "rqodkirfrbpjmt", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_x7WAtnD7CFF_tt_kl_pedr0Dxlq-h7mkgjqLLWn5ITUpc4B
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | False | chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO | False | 0 | False | False | False | []
cache_a2_nolog_hit | 200 | False | chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO | True | 0 | False | False | False | []
cache_a3_plain_hit | 200 | False | chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO | True | 1 | True | False | False | [True]
cache_b1_plain_miss | 200 | True | chatcmpl-EvFJVF4AdMgb0LsrW0FdUmx7IjIzI | False | 1 | True | True | False | [None]
cache_b2_nolog_hit | 200 | True | chatcmpl-EvFJVF4AdMgb0LsrW0FdUmx7IjIzI | True | 0 | False | False | False | []
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-h4-unset-cache_seq_a-c89f5b [{"request_id": "chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO", "cache_hit": "None", "prompt": true, "answer": false, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO_cache_hit1797312263.38391", "cache_hit": "True", "prompt": true, "answer": false, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvFJLYQ4xyX3R6HJX7FlJHgJg6OLO_cache_hit1797312266.4130764", "cache_hit": "True", "prompt": true, "answer": false, "redacted": false, "no_log": null}]
spend rows for qa2-h4-unset-cache_seq_b-ddf692 [{"request_id": "chatcmpl-EvFJVF4AdMgb0LsrW0FdUmx7IjIzI", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvFJVF4AdMgb0LsrW0FdUmx7IjIzI_cache_hit1797312273.1694558", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}]
spend rows for qa2-h4-unset-followup_chat_route_header-0b65ec [{"request_id": "chatcmpl-EvFJcbqnQkgjeZnhSMWgu5hSF09t4", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "335946ca-4425-47b1-b592-dd4c1abd366c", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_x7WAtnD7CFF_tt_kl_pedr0Dxlq-h7mkgjqLLWn5ITUpc4B_S2fmFpqy8WC_pwzNGjBGOEUlxuisUMj68ZUJC4ud1IlBGcOadBmNsSzZQW84GZO2VO8watSVa2XHw
```

#### cb_cases
```text
[chat_nolog] {"case": "chat_nolog", "call_id": "9009fff2-733f-4eef-b0e1-2c4f320e3611", "p": "pm47f34b2ef9f946aa9b6ba746f679bc1b", "u": "rqhomommapfuei", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "ebc72957-a234-485a-9975-2cc79d521b16", "p": "pmba36ab082f4949e6b9ec01c539a6a841", "u": "rqxbionvpvagoz", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "7af09700-e3c2-4f92-8ac5-19122902b44f", "p": "pmdf2767a8acd24f329a7c706a6a784ffa", "u": "rqzxkkhwgirbco", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "c2d846ee-7fe4-44ae-bea1-1df926498656", "p": "pm43713374536840e5932db8b75ef6f64f", "u": "rqqymeytjcikrw", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "6d171e19-be35-4cd4-abe9-2289eb2b5eb4", "p": "pma49a042323e64cfebb76100931ff3ce2", "u": "rqqqzpknuktagd", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "4d3daa73-1ce6-4dc3-87bc-df159f516919", "p": "pmbcfc6faef84b42218424a36f8a0c884e", "u": "rqayqxgnojwhrf", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "77c956b7-d33c-4821-aee3-ec89e1d4533f", "p": "pmd05d56113f09494ab88de8c5fe8039da", "u": "rqczxnlhnhvvfm", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "3bdff795-9bfd-4115-af34-049cfdc16742", "p": "pm65206b43b6214899819e1838aa842c90", "u": "rqmidcmccypemq", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "ba0377c4-ef25-4ec5-9d7b-926aadfd9749", "p": "pmcfc856a26168444dab0b50b77fcbf0e8", "u": "rqqrsiawdlqogu", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "2aeeffc6-9374-491e-b58e-0a1176a50fae", "p": "pm45261f208a5b40028f43a82fba1019ed", "u": "rqdqjandscoaqm", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "c8418d92-93a1-43ff-bed0-06d00869af06", "p": "pm845cda3dbdbf43828282fc21913bea0e", "u": "rqrzgilladrmbp", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "ba2a781b-6380-450a-9bd4-4d8e8ee60d64", "p": "pmac2cbbb985c74d019705e442edafe70d", "u": "rqlyagxlzuwyyg", "status": 200, "answer_ok": true}
[messages_plain] {"case": "messages_plain", "call_id": "fc081c37-07ea-409d-ab4c-9ad56419148e", "p": "pmf7d4fd6d0e434850a21189b85204fcea", "u": "rqdoornfuffqoz", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | complete_input_dict_keys | original_response | response_obj_type | tokens | cost
chat_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_provider_400 | 400 | None | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args'] | ['original_response'] | [['messages', 'model']] | ['<str, 692 chars>'] | ['ModelResponse'] | [58] | [8.475e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | [[]] | ['<str, 2574 chars>'] | ['ModelResponse'] | [56] | [8.325e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [['messages', 'model']] | ['<str, 692 chars>'] | ['ModelResponse'] | [53] | [8.1e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [[]] | ['<str, 2575 chars>'] | ['ResponsesAPIResponse'] | [56] | [8.7e-05]
messages_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['<5 keys incl. input,model>'] | [None] | ['ModelResponse'] | [57] | [8.025e-05]
```

## redact mode, OTel default logger, admin custom callback

### Before, merge base 02108437a48 (b4-redact)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "otel", "custom_cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21605}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cb_cases
```text
[chat_nolog] {"case": "chat_nolog", "call_id": "48e1e6fa-c4df-4d91-bf94-2d9afcbe87d4", "p": "pm243e3c7ced414a26828fba5d8b1759bd", "u": "rqcflsecgsnvoa", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "9cd4c2e4-2eaa-4d78-8273-51fd52f92f5f", "p": "pm9ef80db3be6a4f4491a4ac678ee5487b", "u": "rqglwxqmuflelk", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "6942b561-f807-4298-80d8-a2d5250ff414", "p": "pm3e2746fae5204e41ba1f5ae16b217320", "u": "rqqyroynuvuqbi", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "2c4dc283-2e0d-4880-91a5-23785889747a", "p": "pm13fc3852bcb64b0e8d4ce699967a1991", "u": "rqxgaoyoalgzso", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "76150b73-3f81-4b6c-9977-8ac9e01bd0a4", "p": "pm5bcde2d675f44867a79165e42517223a", "u": "rqauvtjqsqyfsr", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "48badda8-8bea-44df-b17d-ec84510905bc", "p": "pm4f527970dcef4a0085afb9e1f0be974f", "u": "rqfkeojzepehaz", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "f79e3d72-87f8-4812-a2a5-0d6273a1aece", "p": "pm3b2d1f997e9a45bdb0726a2777d7d63f", "u": "rqkqohtztskfzs", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "498d85e5-6822-409f-959e-6e266bdf3ab0", "p": "pmf68072284732403db475e9dde3961f41", "u": "rqcutbyumouqvi", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "dc86d5c6-c1d2-47ff-8397-ca3976b7c303", "p": "pm0d1be31c4ff448aea8e2ab72dc72d773", "u": "rqfgoehwshrmeq", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "59641ed2-7255-44a1-bb43-0d6b3205042a", "p": "pm9284eb1746d64eb1a178d572b004d9ee", "u": "rqtjxsvwooxroh", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "f8fcc523-ed21-4942-a846-a21cff2e6826", "p": "pm904ac112c4e341c1a94439f1d71a2cbb", "u": "rqhrtvvdvftofl", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "e9c02b41-3b88-42c5-acc3-14e85699d349", "p": "pm152279f2d22a4d72b459872e47f91628", "u": "rqfogmlyyhqskw", "status": 200, "answer_ok": true}
[messages_plain] {"case": "messages_plain", "call_id": "2ca97220-a8a0-4b6a-ab3f-2477bbe2400f", "p": "pm5c43e3773bb14273b0d5f5d6bdc5645f", "u": "rqapvuoftddpth", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | complete_input_dict_keys | original_response | response_obj_type | tokens | cost
chat_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_provider_400 | 400 | None | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args'] | ['original_response'] | [['messages', 'model']] | ['<str, 692 chars>'] | ['ModelResponse'] | [59] | [8.925e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | [[]] | ['<str, 2574 chars>'] | ['ModelResponse'] | [59] | [8.925e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [['messages', 'model']] | ['<str, 692 chars>'] | ['ModelResponse'] | [58] | [8.1e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [[]] | ['<str, 2575 chars>'] | ['ResponsesAPIResponse'] | [58] | [8.85e-05]
messages_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['<5 keys incl. input,model>'] | [None] | ['ModelResponse'] | [60] | [8.25e-05]
```

#### cb_stream
```text
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "b6dcd803-a088-486c-ba3b-0a6ac0c43e67", "p": "pm0853bb6cd70547b9be8263038642c01a", "u": "rqxtmsvzvtcvpx", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "d75e03c6-a903-497e-b895-1a1d98e7250c", "p": "pma676145106ea4acc93922b3ddd7e987c", "u": "rqjxxkumpkggzv", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "d4dbd4b8-985f-4f76-9d2e-a4f1e2b65e5b", "p": "pmc749c936b9594f54b07bf863682113e7", "u": "rqkrhetmttakxv", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "eea5891d-40cd-4f8d-a7dc-e24d3a428e4f", "p": "pma44711a2176640e987932a2eabdda17c", "u": "rqttbchzqaqvhz", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "f618d49f-8ec8-44e5-b655-0079ecb2e92b", "p": "pm082a45f1609f4136a349c6df27b1ace3", "u": "rqayofavurlptt", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "69c27211-ee59-490f-8e49-c9fca655c29d", "p": "pm5b098ccce0884de1873c248fbb0d5d45", "u": "rqkeadbwsziveh", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "4a615167-61f4-4a41-96b1-f7063b47257f", "p": "pme57d2b3e3e904b9d9d770682f248e7de", "u": "rqjtuzdjqxcqzy", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | complete_input_dict_keys | original_response | response_obj_type | tokens | cost
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | [['messages', 'model', 'stream', 'stream_options']] | ['<coroutine, 71 chars>'] | ['ModelResponse'] | [57] | [8.774999999999999e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | [['messages', 'model', 'stream', 'stream_options']] | ['<coroutine, 75 chars>'] | ['ModelResponse'] | [56] | [8.325e-05]
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['<5 keys incl. input,model>'] | [None] | ['ModelResponse'] | [57] | [8.400000000000001e-05]
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | []
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | [['input', 'model', 'stream']] | [None] | ['ResponsesAPIResponse'] | [63] | [9.224999999999999e-05]
```

#### cases
```text
[chat_nolog] {"status": 200, "answer": "rqluqvzkmkuodi", "response_id": "chatcmpl-EvFNFAF1dutYKih6U1ppBFXXGa0Rb", "call_id": "39af9511-a75d-446d-89af-7affce1510f2", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[chat_nolog_stream] {"status": 200, "answer": "rqpmvscfppixjc"}
[responses_nolog_stream] {"status": 200, "answer": "rqijkirqhdxdvc", "response_id": "resp_g0ZjP7e6b6f6qNb39HUCdueosEqDlGBhV0Cm0nReAbgOlBbECvzaz36OM1vfvZo6xYgOddJH_zAVXfFqHKAJUmBo2pUnCMG-Qexnu10hyEHnSRUHM7B-cbv4SxxEDAoe1wUEkmbhMoZgJKnyKUAc05lldd51IM9_oDcV_8q7_QRES1_oxBB42QBR6zXQrq1DFR8asUdudlPkBNZq9tnXuh1n2VKUTraYM9jJnDEQ5gjn38SCmnvAPhujhsxAG1LBezI9Avz4MR8p8AsfvkJglWph7La3HKHYJkrsl97aIV9JkdatPRwUIJPfzxPqgJTgrag3AmGP8f2kShQ
[messages_nolog_stream] {"status": 200, "answer": "rqkygimwytegmh", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 45, "output_tokens": 11, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqtbrdxfogffbm\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqtbrdxfogffbm\\\"}\"]", "call_id": "43f1abcf-76e6-4794-8e56-b01f2b2649e1", "tool_desc_marker": "tddbaa372b0ec345629c51bfdac1e4e666"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqsxlpbfvrhmmq\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqsxlpbfvrhmmq\\\"}\"]", "call_id": "686beb9e-d163-4aee-bce4-0442385b3078", "tool_desc_marker": "tddbaa372b0ec345629c51bfdac1e4e666"}
[team_key_nolog] {"status": 200, "answer": "rqbzhwdvxrxhdd", "response_id": "chatcmpl-EvFNKXHaQDNkKZNImdwHEuYoiXWEc", "call_id": "4f69340e-2c03-4976-be92-b2702158cee9", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rqlzseyeekgzet", "response_id": "chatcmpl-EvFNLh8o3k6bYRuESuwZmZZIOIyTj", "call_id": "926e4413-9d25-4b55-b812-c2912ad5b2b8", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rqlzsey eekgz et", "response_id": "chatcmpl-EvFNOO0HFasodFfwBO2eD8FBZO7ic", "call_id": "82133102-7ac6-4ade-a9f5-ee1eb3694679", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-m
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rqlzseyeekgzet", "response_id": "chatcmpl-EvFNP4Ln7bIwyWncp8BQeHVhacwRK", "call_id": "db9ca360-2252-4c56-940b-9f92a17fe96d", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rquczqasifmkmf", "response_id": "chatcmpl-EvFNQRkVz44kcFjdoGO9oFNIY6TkS", "call_id": "9695a65a-cfa3-4753-b267-19e99c8dac79", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rquczqasifmkmf", "response_id": "chatcmpl-EvFNTfS4GT0TW6b5f1SPSucBfhG5g", "call_id": "ca111d04-e54f-4fe7-abcb-4d9255809728", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[followup_native_nolog] {"status": [200, 200], "answer": "rqhqpkjqmcheox", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 200], "answer": "rqtcxozcyxfvud", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqxigpewrqsrgk", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
chat_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
responses_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
messages_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.000246 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_miss | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_hit_after_nolog | 200 | False | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | False | False | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.55e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 7.875e-05 | True | True | True | 1 | True | True | False | ['None']
cache_nolog_hit_after_plain | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
followup_native_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNFAF1dutYKih6U1ppBFXXGa0Rb", "spend": 8.625e-05, "call_id": "39af9511-a75d-446d-89af-7affce1510f2", "spend_request_ids": ["chatcmpl-EvFNFAF1dutYKih6U1ppBFXXGa0Rb"]}
chat_nolog_stream {"spend": 8.175e-05, "spend_request_ids": ["chatcmpl-EvFNGkL6tf7CUkfH8nKOnq3hLue8d"]}
responses_nolog_stream {"response_id": "resp_g0ZjP7e6b6f6qNb39HUCdueosEqDlGBhV0Cm0nReAbgOlBbECvzaz36OM1vfvZo6xYgOddJH_zAVXfFqHKAJUmBo2pUnCMG-Qexnu10hyEHnSRUHM7B-cbv4SxxEDAoe1wUEkmbhMoZgJKnyKUAc05lldd51IM9_oDcV_8q7_QRES1_oxBB42QBR6zXQrq1DFR8asUdudlPkBNZq9tnXuh1n2VKUTraYM9jJnDEQ5gjn38SCmnvAPhujhsxAG1LBezI9Avz4MR8p8AsfvkJglWph7La3HKHYJkrsl97aIV9JkdatPRwUIJPfzxPqgJTgrag3AmGP8f2kShQm5bfhE_S9RQ9dQpPESEF0Yd3KXaRocBje8czJGhLTgr-vpYic7P-4LXZeH_DnPHM0or2PfidHEWldbrMFlkh0WVPhp3yT52j59tyQRKNSg3uEeiqJXQnkbkKxYUQbfeX0AFrUXKEFrItlSnaz_2frFtBDInjwAk-QxU8ONdgLMXL5kGQN9FaA-bhUJuMIm_RGsqcmqnpDOXHwohM=", "spend": 7.725e-05, "spend_requ
messages_nolog_stream {"spend": 8.325e-05, "spend_request_ids": ["msg_8ca14e63-e47d-47e5-9bcf-7e063723694c"]}
tool_call_nolog {"sink_tool_desc": false, "spend": 0.00023925, "call_id": "43f1abcf-76e6-4794-8e56-b01f2b2649e1", "spend_request_ids": ["chatcmpl-EvFNIW5kFjkSjlPNPrc5lTKOkShEH"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.000246, "call_id": "686beb9e-d163-4aee-bce4-0442385b3078", "spend_request_ids": ["chatcmpl-EvFNJ2BikrnPJs41qsQ59eigkIUkt"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNKXHaQDNkKZNImdwHEuYoiXWEc", "team_spend": 8.400000000000001e-05, "spend": 8.4e-05, "call_id": "4f69340e-2c03-4976-be92-b2702158cee9", "spend_request_ids": ["chatcmpl-EvFNKXHaQDNkKZNImdwHEuYoiXWEc"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvFNLh8o3k6bYRuESuwZmZZIOIyTj", "spend": 8.55e-05, "call_id": "926e4413-9d25-4b55-b812-c2912ad5b2b8", "spend_request_ids": ["chatcmpl-EvFNLh8o3k6bYRuESuwZmZZIOIyTj"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNOO0HFasodFfwBO2eD8FBZO7ic", "spend": 8.55e-05, "call_id": "82133102-7ac6-4ade-a9f5-ee1eb3694679", "spend_request_ids": ["chatcmpl-EvFNOO0HFasodFfwBO2eD8FBZO7ic"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNP4Ln7bIwyWncp8BQeHVhacwRK", "spend": 8.55e-05, "call_id": "db9ca360-2252-4c56-940b-9f92a17fe96d", "spend_request_ids": ["chatcmpl-EvFNP4Ln7bIwyWncp8BQeHVhacwRK"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvFNQRkVz44kcFjdoGO9oFNIY6TkS", "spend": 7.875e-05, "call_id": "9695a65a-cfa3-4753-b267-19e99c8dac79", "spend_request_ids": ["chatcmpl-EvFNQRkVz44kcFjdoGO9oFNIY6TkS"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvFNTfS4GT0TW6b5f1SPSucBfhG5g", "spend": 8.325e-05, "call_id": "ca111d04-e54f-4fe7-abcb-4d9255809728", "spend_request_ids": ["chatcmpl-EvFNTfS4GT0TW6b5f1SPSucBfhG5g"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.000195, "spend_request_ids": ["resp_SlS1ipQg7Z5sS2xZJ5nKXdjvUXqp7tkzm_R_sxd3JNmlwxHCv5cQbuIW-p-wxQ5KyuZjpckP_NrJU-hXYY5QurA2LMQbDq1Q3JRC9s2h2fJVo65DRBzmJSnznQLwUKQO9nnwqgAsKBAUcSDAapTbp7w5tISZx-C6cYiMwIHB3tpvXiMYhYaOxxgJpNWBpNEatYKSFMvKvzzcXcFiPZG9dLrFZTdDPijm3xBWZNwPR2u_RTCGxX780tD7Oqn3Wvr3kLQmWX0BBpubuJ6lI__rXRtbw6TtSu9aQ3ZbsZUt2lxAzK73TO9U-_2EbInbluRDlJFTXzQCFfv2CZtBm5sQwxp84Bc3gVc0ENh5lWB3QLUJsuoPneOXfq8TXhSZfPGOqzA0Zni1kvRZ4Oy5-IKraozXcWyEi0W2xMPnPUV2FQZ8KYDJA1QRSfXWp2sfTO5bXi72iHX18_JIbhnRsJgZ5rZ4XabT_BktO4fzUVpQo9vUNASggAJ6X8qRccs
followup_chat_route_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvFNnrKiuCrzOxgaCIpEkUWDd9Tjt", "chatcmpl-EvFNfQmZ3wCrTo0A6ISwzdZQp4ydH"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvFNxSA8cxb7wdtrbXzVByDFw5530", "chatcmpl-EvFNoRmhPCUTxOFhL1d31wvCUnomJ"]}
```

#### cases2
```text
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-b4-redact-cache_seq_a-fc21e0", "key": "sk-<rig virtual key>", "prompt_marker": "pmcf692a0b39554ac4af3d2fd64de2b436", "answer_marker": "rqgzxxuszavljk", "status": 200, "answer": "rqgzxxuszavljk", "response_id": "chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-b4-redact-cache_seq_a-fc21e0", "key": "sk-<rig virtual key>", "prompt_marker": "pmcf692a0b39554ac4af3d2fd64de2b436", "answer_marker": "rqgzxxuszavljk", "status": 200, "answer": "rqgzxxuszavljk", "response_id": "chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA"
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-b4-redact-cache_seq_a-fc21e0", "key": "sk-<rig virtual key>", "prompt_marker": "pmcf692a0b39554ac4af3d2fd64de2b436", "answer_marker": "rqgzxxuszavljk", "status": 200, "answer": "rqgzxxuszavljk", "response_id": "chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA"
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-b4-redact-cache_seq_b-e8c37f", "key": "sk-<rig virtual key>", "prompt_marker": "pm447be5a2dc8c409293eca5091ecb0ef9", "answer_marker": "rquhotekgincnw", "status": 200, "answer": "rquhotekgincnw", "response_id": "chatcmpl-EvFOdL9fbBLHn1PXfeicsKb5Fzkhg
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-b4-redact-cache_seq_b-e8c37f", "key": "sk-<rig virtual key>", "prompt_marker": "pm447be5a2dc8c409293eca5091ecb0ef9", "answer_marker": "rquhotekgincnw", "status": 200, "answer": "rquhotekgincnw", "response_id": "chatcmpl-EvFOdL9fbBLHn1PXfeicsKb5Fzkhg"
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-b4-redact-followup_chat_route_header-abdd81", "key": "sk-<rig virtual key>", "prompt_marker": "pm5cb360a36fd54567a5c220a2eb29fc1a", "answer_marker": "rqdehfckvunkci", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_LlfTZ5yRGdpvUgXuLblJOiT1BlWaUqf1iLb54w7QaqRKG_
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | True | chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA | False | 0 | False | False | False | []
cache_a2_nolog_hit | 200 | True | chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA | True | 0 | False | False | False | []
cache_a3_plain_hit | 200 | True | chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA | True | 1 | True | True | False | [True]
cache_b1_plain_miss | 200 | True | chatcmpl-EvFOdL9fbBLHn1PXfeicsKb5Fzkhg | False | 1 | True | True | False | [None]
cache_b2_nolog_hit | 200 | True | chatcmpl-EvFOdL9fbBLHn1PXfeicsKb5Fzkhg | True | 0 | False | False | False | []
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-b4-redact-cache_seq_a-fc21e0 [{"request_id": "chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA_cache_hit1797312581.015088", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvFOTeq12eCh5VAuvePxWRENRUJWA_cache_hit1797312584.0443234", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": null}]
spend rows for qa2-b4-redact-cache_seq_b-e8c37f [{"request_id": "chatcmpl-EvFOdL9fbBLHn1PXfeicsKb5Fzkhg", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvFOdL9fbBLHn1PXfeicsKb5Fzkhg_cache_hit1797312590.6621082", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}]
spend rows for qa2-b4-redact-followup_chat_route_header-abdd81 [{"request_id": "chatcmpl-EvFOkorGL4cT0FBmu9VOAqwNVJYI7", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "78d61f30-104b-4eb6-b70a-1a6c12328df1", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_LlfTZ5yRGdpvUgXuLblJOiT1BlWaUqf1iLb54w7QaqRKG_8iag8EH-s9dxRtzHWLg_bnkg52hnOIabWWPL87WETO-HaLIU-MU4Umv4ICkxjOjHmiyK7O9g5wkkyCI
```

#### burst
```text
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 42,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 50,
  "p50_s": 70.29,
  "max_s": 120.19
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 34,
  "sink_events": 34,
  "sink_prompt": 34,
  "spend_prompt": 50,
  "p50_s": 70.4,
  "max_s": 120.16
 },
 "redis_down/nolog": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 10,
  "p50_s": 1.17,
  "max_s": 1.38
 },
 "redis_down/plain": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 10,
  "spend_prompt": 10,
  "p50_s": 1.08,
  "max_s": 1.31
 },
 "redis_back/nolog": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 5,
  "p50_s": 0.82,
  "max_s": 0.87
 },
 "redis_back/plain": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 5,
  "spend_prompt": 5,
  "p50_s": 0.85,
  "max_s": 1.41
 },
 "burst_wall_secs": 120.21,
 "outage_wall_secs": 1.38,
 "recovery_wall_secs": 1.42,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

#### burst2
```text
$ python -I /tmp/lit11195-qa-burst.py 21600 b4-redact /tmp/lit11195-qa-b4-redact/burst2.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 49,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 50,
  "p50_s": 3.3,
  "max_s": 120.21
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200"
  ],
  "client_ok": 50,
  "sink_events": 50,
  "sink_prompt": 50,
  "spend_prompt": 50,
  "p50_s": 3.08,
  "max_s": 70.95
 },
 "redis_down/nolog": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 10,
  "p50_s": 1.05,
  "max_s": 1.11
 },
 "redis_down/plain": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 10,
  "spend_prompt": 10,
  "p50_s": 1.02,
  "max_s": 1.2
 },
 "redis_back/nolog": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 5,
  "p50_s": 0.78,
  "max_s": 0.87
 },
 "redis_back/plain": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 5,
  "spend_prompt": 5,
  "p50_s": 0.86,
  "max_s": 0.94
 },
 "burst_wall_secs": 120.25,
 "outage_wall_secs": 1.21,
 "recovery_wall_secs": 0.94,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

#### burst3
```text
$ python -I /tmp/lit11195-qa-burst.py 21600 b4-redact /tmp/lit11195-qa-b4-redact/burst3.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 43,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 50,
  "p50_s": 2.65,
  "max_s": 120.21
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 34,
  "sink_events": 34,
  "sink_prompt": 34,
  "spend_prompt": 50,
  "p50_s": 70.81,
  "max_s": 120.19
 },
 "redis_down/nolog": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 10,
  "p50_s": 1.23,
  "max_s": 1.29
 },
 "redis_down/plain": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 10,
  "spend_prompt": 10,
  "p50_s": 1.28,
  "max_s": 2.04
 },
 "redis_back/nolog": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 5,
  "p50_s": 0.7,
  "max_s": 0.85
 },
 "redis_back/plain": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 5,
  "spend_prompt": 5,
  "p50_s": 0.7,
  "max_s": 0.97
 },
 "burst_wall_secs": 120.24,
 "outage_wall_secs": 2.05,
 "recovery_wall_secs": 0.97,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

### After, ec7a4cec7d7 (h4-redact)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "otel", "custom_cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21606}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cb_cases
```text
[chat_nolog] {"case": "chat_nolog", "call_id": "2ef3f750-8f2c-4384-96af-626135d65015", "p": "pm289ed6bb3cea4abc95cfed779129fbc4", "u": "rqgxtxecusqmem", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "645d2e42-db27-478c-8d82-f669645c7bde", "p": "pmebdd382400974058b831e0451a1fdde1", "u": "rqitzfwlbrrfob", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "ab819db9-3799-49fa-9636-c7219e08ac74", "p": "pmb0eec0cc348e44a28e867db320d3ab42", "u": "rqrwhegygwdejv", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "f5604c9c-ae52-49f1-a08b-faa20075e617", "p": "pmc554bb91352a4eadbb9458637839ad4b", "u": "rqsgipgxhzrfap", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "70001360-3072-4cd0-a3c7-a6e357ade01c", "p": "pm76adc4a97eb04c8c85ce7c9750b56783", "u": "rqhasnbyzdzoau", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "89b9ac6f-0c45-43e1-b665-4aa02d46615f", "p": "pm13eb8591ae2943449d3fbf8a3391e6dc", "u": "rqnlxxfpqgewub", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "4214f8f7-720b-452c-84f1-7257bd8becb1", "p": "pm728c9a0aa6e9493a882cf2a858eabd08", "u": "rqcshelgqriwcf", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "edbd53ab-0b9c-4ec3-9715-5f407ccee81b", "p": "pmbaa02b0494f34508bc1156f886e1b409", "u": "rqzoptzgcpguhr", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "7c3fd5db-2d29-431a-90ef-feb55c980051", "p": "pma3ee14b99df94e1991a06df2e75343dc", "u": "rqpyemnlswaesg", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "f5df60c3-9b8d-4d9a-b312-c1d31950a31b", "p": "pm925737386b3847c7bd258fc164a65abb", "u": "rqggfveznkbbls", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "2e8a630e-9c1c-47c0-8d7f-4e94145dc684", "p": "pma90e50ecc94749b5ad369d1038d06865", "u": "rqgnnusjuljmqc", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "1723f991-1ac7-43c9-84ae-419b7cc02885", "p": "pm2c824bd730b8472e94941b74a716e501", "u": "rqkfqqypaimcyw", "status": 200, "answer_ok": true}
[messages_plain] {"case": "messages_plain", "call_id": "e8e69266-f999-46b0-907a-f22fb9c97a25", "p": "pmb24ec589ff474fbf9e57b100632d54e8", "u": "rqqvsakhrjqwpp", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | complete_input_dict_keys | original_response | response_obj_type | tokens | cost
chat_nolog | 200 | True | 1 | ['success'] | [] | [] | [['model']] | ['redacted-by-litellm'] | ['ModelResponse'] | [53] | [7.725000000000001e-05]
chat_nolog_stream | 200 | True | 1 | ['success'] | [] | ['served_output_texts'] | [['model']] | ['redacted-by-litellm'] | ['ModelResponse'] | [55] | [7.875e-05]
responses_nolog | 200 | True | 1 | ['success'] | [] | [] | [[]] | ['redacted-by-litellm'] | ['ResponsesAPIResponse'] | [58] | [8.85e-05]
responses_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | [['model']] | [None] | ['ResponsesAPIResponse'] | [54] | [8.175000000000001e-05]
messages_nolog | 200 | True | 1 | ['success'] | [] | [] | [[]] | ['redacted-by-litellm'] | ['ModelResponse'] | [57] | [8.400000000000001e-05]
messages_nolog_stream | 200 | True | 1 | ['success'] | [] | ['served_output_texts'] | [['model']] | [None] | ['ModelResponse'] | [58] | [8.475e-05]
tool_call_nolog | 200 | True | 1 | ['success'] | [] | [] | [['model', 'tool_choice', 'tools']] | ['redacted-by-litellm'] | ['ModelResponse'] | [187] | [0.00023024999999999999]
chat_nolog_provider_400 | 400 | None | 1 | ['failure'] | [] | [] | [['model']] | [None] | ['NoneType'] | [0] | [0.0]
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args'] | ['original_response'] | [['messages', 'model']] | ['<str, 692 chars>'] | ['ModelResponse'] | [57] | [8.025e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | [[]] | ['<str, 2574 chars>'] | ['ModelResponse'] | [54] | [8.175000000000001e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [['messages', 'model']] | ['<str, 691 chars>'] | ['ModelResponse'] | [55] | [7.500000000000001e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | [[]] | ['<str, 2575 chars>'] | ['ResponsesAPIResponse'] | [56] | [8.325e-05]
messages_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['<5 keys incl. input,model>'] | [None] | ['ModelResponse'] | [58] | [8.85e-05]
```

#### cb_stream
```text
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "4487ecdd-dfd6-440a-a612-76e0886dd1de", "p": "pm05f80cdfb72c42acae4c2607f7b87a01", "u": "rqweeebppzlwqp", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "eaa2180f-71f5-4453-8875-183e59abb3a5", "p": "pmce550c9eac254c1f856f1dd7f31acb3c", "u": "rqlfixsismcahx", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "d6e98b51-3839-4226-ae1c-a3e5a719a9ec", "p": "pmce60a572e480417897c56838efd47cc5", "u": "rqcbfyernyfqlr", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "591d6d1c-e4bb-46e7-99f2-54295d13411a", "p": "pm1e30d2d0d083428d90f3373474d2ec61", "u": "rqbamxcflncwpy", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "efb93235-a2dd-4b24-8525-d46d5ca7de5d", "p": "pm11c86688824e4f569c5b4b0db1d335e6", "u": "rqwrmxbypmfemt", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "451f584f-9c48-493f-87bd-7afdfb8185ad", "p": "pm5de9846248374f2c9f1f5ed497a5ff65", "u": "rqlubqkaaeupgv", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "4cce9101-741b-4fbf-825a-373eef104636", "p": "pm61ac0f96a4814ef2b4b7093e3f70cf33", "u": "rqgxtjtfyuzedm", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | complete_input_dict_keys | original_response | response_obj_type | tokens | cost
chat_nolog_stream | 200 | True | 1 | ['success'] | [] | ['served_output_texts'] | [['model']] | ['redacted-by-litellm'] | ['ModelResponse'] | [58] | [8.1e-05]
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | [['messages', 'model', 'stream', 'stream_options']] | ['<coroutine, 71 chars>'] | ['ModelResponse'] | [58] | [8.475e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | [['messages', 'model', 'stream', 'stream_options']] | ['<coroutine, 71 chars>'] | ['ModelResponse'] | [53] | [7.725000000000001e-05]
messages_nolog_stream | 200 | True | 1 | ['success'] | [] | ['served_output_texts'] | [['model']] | [None] | ['ModelResponse'] | [59] | [8.925e-05]
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['<5 keys incl. input,model>'] | [None] | ['ModelResponse'] | [60] | [8.625000000000001e-05]
responses_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | [['model']] | [None] | ['ResponsesAPIResponse'] | [60] | [8.999999999999999e-05]
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | [['input', 'model', 'stream']] | [None] | ['ResponsesAPIResponse'] | [63] | [9.6e-05]
```

#### cases
```text
[chat_nolog] {"status": 200, "answer": "rqhcntefkebzrd", "response_id": "chatcmpl-EvFNFRFvS8Lt8rMWVLbJpzg4PyoBx", "call_id": "51ccafaa-aee7-4836-8066-93171c759e43", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[chat_nolog_stream] {"status": 200, "answer": "rqjtpdbfdwckhz"}
[responses_nolog_stream] {"status": 200, "answer": "rqrnzmrppemrhh", "response_id": "resp_v6htJ_3Ebn59J7fDtk2XBr8hXU4DU8ItCy4fwG0VmVdL6ETU2erdtCG8rwbmWjxeefaks0BWSL9qQywJEPyY8ubnkg_zueiHapv5RvJlCJx1Ox1AIfDQ4GYe_HZc3QbRRUhu0gZWDQERp8QJRh3e4C7iLgdBMMHrKwdCZUxC49wgHvn-GmKEB0hwpeZy-UbIC1E-3pXS-3XpkmGDxKNJONjSrW02CoCIMRo_YOHUbyj34aSstPT-vbsGqRW5OBlcMVRllEuMlSOOwXp-UxSH7alIbSD5O8OUOx8ojiuor_HcpVuxs7f-EourTUX0OFo0ETR-UBhIGBVhvTk
[messages_nolog_stream] {"status": 200, "answer": "rqmzmwpbfrauyi", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 47, "output_tokens": 11, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqjxnfvobzlnpf\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqjxnfvobzlnpf\\\"}\"]", "call_id": "b490164f-0fdd-4de3-8bbd-84573e920d99", "tool_desc_marker": "tdcece8c40864643399f71a03c1bc7585a"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqidsfrvdjtqvr\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqidsfrvdjtqvr\\\"}\"]", "call_id": "d841cfae-3bc8-4cd6-a13a-872d4add8dab", "tool_desc_marker": "tdcece8c40864643399f71a03c1bc7585a"}
[team_key_nolog] {"status": 200, "answer": "rqopnpgpbdjyqd", "response_id": "chatcmpl-EvFNKaKbl29QeXkx5dz3KjFoJdufN", "call_id": "178e7d94-b68a-4e9d-89c5-fbec67808a24", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rqcbppiuchqeqi", "response_id": "chatcmpl-EvFNKo5i1PWgpYsXNeqzEWWJRHRhw", "call_id": "c6279541-53f0-41b2-8f57-23d4bccbb2ed", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rqcbppiuchqeqi", "response_id": "chatcmpl-EvFNOEBvSggrQUYoaJU5w8WFfVHOM", "call_id": "2852f027-7d6f-49c3-a38b-0c14dfba4f38", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rqcbppiuchqeqi", "response_id": "chatcmpl-EvFNPw1Fej27QhaliXIB6GRrWf1KH", "call_id": "c20f8b8f-592a-490a-a9cb-c353f383587a", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rqodgucxxfiirv", "response_id": "chatcmpl-EvFNPdXQmsL7Q3ljvxHhBp2wsFIEU", "call_id": "ed884566-3394-4383-94b4-afe1d28a249d", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rqodgucxxfiirv", "response_id": "chatcmpl-EvFNTa1vgyVjpZ5FKJJGfYqtNJv5O", "call_id": "c21357c7-aa6b-433a-8283-425dab2a2f89", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[followup_native_nolog] {"status": [200, 200], "answer": "rqxeatzqowaixy", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 400], "answer": null, "turn1_answer": "ok", "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_QarkhYSspsmWhEN0ymDTrdPCSdUC_CqePdydon7_TbKlJkFE13eeipg9eAW1zM9JQa0R_xlUkqmHxQDxGGTZnCgIrrD0H9XS3eEQwrIY4oTMUIr56kZqYrA1QO4FV5KqkgxNDD7Ty94W47k4gwPNIaxBwgX08mcGqEQPYicocLBW9C0utLx4CLHwk2fsk7r4uegvCq0MvV10QpnhC1xdqRV_jPlTc97Ye", "turn1_error": null,
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqvlfgytngoond", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.175e-05 | True | False | False | 1 | False | False | True | ['True']
chat_nolog_stream | 200 | True | 1 | ['success'] | False | False | True | ['False'] | 1.0 | 8.325e-05 | True | False | False | 1 | False | False | True | ['True']
responses_nolog_stream | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.775e-05 | True | False | False | 1 | False | False | True | ['True']
messages_nolog_stream | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.475e-05 | True | False | False | 1 | False | False | True | ['True']
tool_call_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.00024825 | True | False | False | 1 | False | False | True | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.00024 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.325e-05 | True | False | False | 1 | False | False | True | ['True']
cache_nolog_miss | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 7.95e-05 | True | False | False | 1 | False | False | True | ['True']
cache_nolog_hit_after_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.4e-05 | True | False | False | 1 | False | False | True | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.4e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.4e-05 | True | True | True | 1 | True | True | False | ['None']
cache_nolog_hit_after_plain | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.4e-05 | True | False | False | 1 | False | False | True | ['True']
followup_native_nolog | [200, 200] | True | 2 | ['success'] | False | False | True | ['None'] | 2.0 | 0.0001665 | True | False | False | 2 | False | False | True | ['True']
followup_chat_route_nolog | [200, 400] | False | 2 | ['failure', 'success'] | False | False | True | ['False', 'None'] | 1.0 | 0.0 | True | False | False | 2 | False | False | True | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNFRFvS8Lt8rMWVLbJpzg4PyoBx", "spend": 8.175e-05, "call_id": "51ccafaa-aee7-4836-8066-93171c759e43", "spend_request_ids": ["chatcmpl-EvFNFRFvS8Lt8rMWVLbJpzg4PyoBx"]}
chat_nolog_stream {"spend": 8.325e-05, "spend_request_ids": ["chatcmpl-EvFNG66SacNyWggg8AjbgftXuTBpG"]}
responses_nolog_stream {"response_id": "resp_v6htJ_3Ebn59J7fDtk2XBr8hXU4DU8ItCy4fwG0VmVdL6ETU2erdtCG8rwbmWjxeefaks0BWSL9qQywJEPyY8ubnkg_zueiHapv5RvJlCJx1Ox1AIfDQ4GYe_HZc3QbRRUhu0gZWDQERp8QJRh3e4C7iLgdBMMHrKwdCZUxC49wgHvn-GmKEB0hwpeZy-UbIC1E-3pXS-3XpkmGDxKNJONjSrW02CoCIMRo_YOHUbyj34aSstPT-vbsGqRW5OBlcMVRllEuMlSOOwXp-UxSH7alIbSD5O8OUOx8ojiuor_HcpVuxs7f-EourTUX0OFo0ETR-UBhIGBVhvTktalc5J2MhOqnophklY6oM30bdMhLT603F4MhFvz7Vbldd26wubEp9QWb8rDviFlb_hGMA10ELwTukP075z0reHSpSjjvDTqdtZz-OpsEhlszmvgujFahDEDAG8A_ftryf8-6mMitbHkti9Gj7myZKgSDi2t8RfO_jy9FMFTsEaUYrR7SMN9Fna1kY16HdCDhdqERlwW5HFUssxzo=", "spend": 8.775e-05, "spend_requ
messages_nolog_stream {"spend": 8.475e-05, "spend_request_ids": ["msg_d89dbb00-d224-4e0b-b2f0-ad1a7771d169"]}
tool_call_nolog {"sink_tool_desc": true, "spend": 0.00024825, "call_id": "b490164f-0fdd-4de3-8bbd-84573e920d99", "spend_request_ids": ["chatcmpl-EvFNI1u30VzrPj2NVgpU0YxhKQIXn"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.00024, "call_id": "d841cfae-3bc8-4cd6-a13a-872d4add8dab", "spend_request_ids": ["chatcmpl-EvFNJl3mCwsoDvGiPpi6yBwXOv054"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNKaKbl29QeXkx5dz3KjFoJdufN", "team_spend": 8.325e-05, "spend": 8.325e-05, "call_id": "178e7d94-b68a-4e9d-89c5-fbec67808a24", "spend_request_ids": ["chatcmpl-EvFNKaKbl29QeXkx5dz3KjFoJdufN"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvFNKo5i1PWgpYsXNeqzEWWJRHRhw", "spend": 7.95e-05, "call_id": "c6279541-53f0-41b2-8f57-23d4bccbb2ed", "spend_request_ids": ["chatcmpl-EvFNKo5i1PWgpYsXNeqzEWWJRHRhw"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNOEBvSggrQUYoaJU5w8WFfVHOM", "spend": 8.4e-05, "call_id": "2852f027-7d6f-49c3-a38b-0c14dfba4f38", "spend_request_ids": ["chatcmpl-EvFNOEBvSggrQUYoaJU5w8WFfVHOM"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvFNPw1Fej27QhaliXIB6GRrWf1KH", "spend": 8.4e-05, "call_id": "c20f8b8f-592a-490a-a9cb-c353f383587a", "spend_request_ids": ["chatcmpl-EvFNPw1Fej27QhaliXIB6GRrWf1KH"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvFNPdXQmsL7Q3ljvxHhBp2wsFIEU", "spend": 8.4e-05, "call_id": "ed884566-3394-4383-94b4-afe1d28a249d", "spend_request_ids": ["chatcmpl-EvFNPdXQmsL7Q3ljvxHhBp2wsFIEU"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvFNTa1vgyVjpZ5FKJJGfYqtNJv5O", "spend": 8.4e-05, "call_id": "c21357c7-aa6b-433a-8283-425dab2a2f89", "spend_request_ids": ["chatcmpl-EvFNTa1vgyVjpZ5FKJJGfYqtNJv5O"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0001665, "spend_request_ids": ["resp_mcoXAvKGqjiiDeiZV9adOGYwgq4jJtGR_FIb2xkvb6TvRXzxhdVSwo2TiJRNJY22SLXronnNcWKECxj6ODQaO5bPXC29QnXoVwZIDc9Km969i466fe6LU7y8O-b2ZIvQO-Xl1FpRTSelCG16lCv8tKHPOAtgZMznnRGELlS5HDInCLAecfWTC89QMkmjJ27K3e-OlP5x0brjMJK6qL7W6JcIIODN5dTdTKB_X797U1PZs2ypMogQcD_evvWLchyDYzvEqRAMrAu99tMsZU5SUgQ-l92afPoJJjKKVdlwpRQaEI2imaC05aI3DNdbBQJA-aL47WiLj_KMN00eQMi-m1C9A953i1bYQ0pRkUuyb_rfmMubetmQpfpwiXPNuWi5pIKVAGs6Mt8qRpoUxeeizws-dMNcrSspvYyJXAW8fCMzDYZPcsHiyYo6UGQCPERElnZCNWvKNBy5pwJWiCFtjpzri5AYztnlMPncVKe1hun0xz-QLJydg8rly8
followup_chat_route_nolog {"turn2_recalled": false, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_QarkhYSspsmWhEN0ymDTrdPCSdUC_CqePdydon7_TbKlJkFE13eeipg9eAW1zM9JQa0R_xlUkqmHxQDxGGTZnCgIrrD0H9XS3eEQwrIY4oTMUIr56kZqYrA1QO4FV5KqkgxNDD7Ty94W47k4gwPNIaxBwgX08mcGqEQPYicocLBW9C0utLx4CLHwk2fsk7r4uegvCq0MvV10QpnhC1xdqRV_jPlTc97Ye", "spend": 0.0, "spend_request_ids": ["baa6835b-1185-4414-8cc3-1d9690cb6df0", "chatcmpl-EvFNev27M72NpOPofThuptcCvXb5A"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvFNvSHmugTbsqqa3QOreRifbuF36", "chatcmpl-EvFNmOXopKcm6t6bj6ufDt9RCeUOD"]}
```

#### cases2
```text
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-h4-redact-cache_seq_a-adcc06", "key": "sk-<rig virtual key>", "prompt_marker": "pm768be2ebe9e0484a99287897750ea1e8", "answer_marker": "rqkdtnjnejomnf", "status": 200, "answer": "rqkdtnjnejomnf", "response_id": "chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-h4-redact-cache_seq_a-adcc06", "key": "sk-<rig virtual key>", "prompt_marker": "pm768be2ebe9e0484a99287897750ea1e8", "answer_marker": "rqkdtnjnejomnf", "status": 200, "answer": "rqkdtnjnejomnf", "response_id": "chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC"
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-h4-redact-cache_seq_a-adcc06", "key": "sk-<rig virtual key>", "prompt_marker": "pm768be2ebe9e0484a99287897750ea1e8", "answer_marker": "rqkdtnjnejomnf", "status": 200, "answer": "rqkdtnjnejomnf", "response_id": "chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC"
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-h4-redact-cache_seq_b-c38427", "key": "sk-<rig virtual key>", "prompt_marker": "pm396805ea80d2498ca67a89dbc6ca3eef", "answer_marker": "rqhudbqapalojm", "status": 200, "answer": "rqhudbqapalojm", "response_id": "chatcmpl-EvFOblWuFD6ksoLdTgzH1zj6MViL6
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-h4-redact-cache_seq_b-c38427", "key": "sk-<rig virtual key>", "prompt_marker": "pm396805ea80d2498ca67a89dbc6ca3eef", "answer_marker": "rqhudbqapalojm", "status": 200, "answer": "rqhudbqapalojm", "response_id": "chatcmpl-EvFOblWuFD6ksoLdTgzH1zj6MViL6"
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-h4-redact-followup_chat_route_header-0eb799", "key": "sk-<rig virtual key>", "prompt_marker": "pm21574ec218f94d7a84b9888fafc02eeb", "answer_marker": "rqgokgcogcfwjy", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_uwZzKJLRy1_Myqn_jMYMkgEkqySUD7_6g_RP1CoZ0W2xKX
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | True | chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC | False | 1 | False | False | True | [None]
cache_a2_nolog_hit | 200 | True | chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC | True | 1 | False | False | True | [True]
cache_a3_plain_hit | 200 | True | chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC | True | 1 | True | True | False | [True]
cache_b1_plain_miss | 200 | True | chatcmpl-EvFOblWuFD6ksoLdTgzH1zj6MViL6 | False | 1 | True | True | False | [None]
cache_b2_nolog_hit | 200 | True | chatcmpl-EvFOblWuFD6ksoLdTgzH1zj6MViL6 | True | 1 | False | False | True | [True]
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-h4-redact-cache_seq_a-adcc06 [{"request_id": "chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": true}, {"request_id": "chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC_cache_hit1797312579.3207934", "cache_hit": "True", "prompt": false, "answer": false, "redacted": true, "no_log": true}, {"request_id": "chatcmpl-EvFORDJpZHU4fDT7wW5GY8etryqeC_cache_hit1797312582.355135", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": null}]
spend rows for qa2-h4-redact-cache_seq_b-c38427 [{"request_id": "chatcmpl-EvFOblWuFD6ksoLdTgzH1zj6MViL6", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvFOblWuFD6ksoLdTgzH1zj6MViL6_cache_hit1797312589.1259758", "cache_hit": "True", "prompt": false, "answer": false, "redacted": true, "no_log": true}]
spend rows for qa2-h4-redact-followup_chat_route_header-0eb799 [{"request_id": "chatcmpl-EvFOi3oaVKWBkCHmxhyDT8JrgvCLl", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "72e8ffd7-25d8-47c6-adce-078af55d85ef", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_uwZzKJLRy1_Myqn_jMYMkgEkqySUD7_6g_RP1CoZ0W2xKXpm9RmhXnUKo3euQNvK1faK6xqKlF9mh2du4uPqmLUsbEdS4KUNOWvt2_tHdc7ABuQ3RL4ANmieoMke8
```

#### burst
```text
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200"
  ],
  "client_ok": 50,
  "sink_events": 50,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 2.54,
  "max_s": 3.62
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200"
  ],
  "client_ok": 50,
  "sink_events": 50,
  "sink_prompt": 50,
  "spend_prompt": 50,
  "p50_s": 3.25,
  "max_s": 3.46
 },
 "redis_down/nolog": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 0.9,
  "max_s": 1.18
 },
 "redis_down/plain": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 10,
  "spend_prompt": 10,
  "p50_s": 0.9,
  "max_s": 0.97
 },
 "redis_back/nolog": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 0.93,
  "max_s": 0.94
 },
 "redis_back/plain": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 5,
  "spend_prompt": 5,
  "p50_s": 0.79,
  "max_s": 0.94
 },
 "burst_wall_secs": 3.69,
 "outage_wall_secs": 1.18,
 "recovery_wall_secs": 0.94,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

#### burst2
```text
$ python -I /tmp/lit11195-qa-burst.py 21601 h4-redact /tmp/lit11195-qa-h4-redact/burst2.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 41,
  "sink_events": 41,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 71.28,
  "max_s": 120.26
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 42,
  "sink_events": 42,
  "sink_prompt": 42,
  "spend_prompt": 50,
  "p50_s": 70.9,
  "max_s": 120.24
 },
 "redis_down/nolog": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 0.99,
  "max_s": 1.23
 },
 "redis_down/plain": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 10,
  "spend_prompt": 10,
  "p50_s": 1.27,
  "max_s": 1.42
 },
 "redis_back/nolog": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 0.78,
  "max_s": 0.89
 },
 "redis_back/plain": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 5,
  "spend_prompt": 5,
  "p50_s": 0.82,
  "max_s": 0.89
 },
 "burst_wall_secs": 120.29,
 "outage_wall_secs": 1.43,
 "recovery_wall_secs": 0.89,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

#### burst3
```text
$ python -I /tmp/lit11195-qa-burst.py 21601 h4-redact /tmp/lit11195-qa-h4-redact/burst3.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 43,
  "sink_events": 43,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 2.67,
  "max_s": 120.2
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 43,
  "sink_events": 43,
  "sink_prompt": 43,
  "spend_prompt": 50,
  "p50_s": 38.33,
  "max_s": 120.18
 },
 "redis_down/nolog": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 1.12,
  "max_s": 1.49
 },
 "redis_down/plain": {
  "n": 10,
  "statuses": [
   "200"
  ],
  "client_ok": 10,
  "sink_events": 10,
  "sink_prompt": 10,
  "spend_prompt": 10,
  "p50_s": 1.08,
  "max_s": 1.39
 },
 "redis_back/nolog": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 0.77,
  "max_s": 1.02
 },
 "redis_back/plain": {
  "n": 5,
  "statuses": [
   "200"
  ],
  "client_ok": 5,
  "sink_events": 5,
  "sink_prompt": 5,
  "spend_prompt": 5,
  "p50_s": 0.86,
  "max_s": 1.02
 },
 "burst_wall_secs": 120.22,
 "outage_wall_secs": 1.49,
 "recovery_wall_secs": 1.02,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

## redact mode, admin CustomLoggerV2 with honors_no_log

### Before, merge base 02108437a48 (b4-v2r)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "custom_cb.handler", "v2cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21609}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases
```text
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-b4-v2r-chat_nolog-963f52", "p": "pmde912894d610487aa8d1862a56faeb5d", "status": 200, "call_id": "4305885e-d560-46e7-9787-4a6d0438b268", "client": "ok", "secs": 1.0}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-b4-v2r-responses_nolog-4be159", "p": "pm2ff645d47ae34de1b816f59e79f8efbc", "status": 200, "call_id": "de6004c0-45ad-4502-ac9b-93fefc6c3bcf", "client": "ok", "secs": 1.2}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-b4-v2r-messages_nolog-af7c9d", "p": "pmc178b8cd47074d15b9f46072178f7d61", "status": 200, "call_id": "7a6f55a3-4f40-49e4-85e6-cc5408a439bf", "client": "ok", "secs": 1.1}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-b4-v2r-moderation_nolog-2a3456", "p": "pm486fcc5726ff4c22b287c76dc2ac95ac", "status": 200, "call_id": "2e0f37b9-1892-498e-ba2d-a752621b6905", "client": "flagged=False", "secs": 1.2}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-b4-v2r-image_nolog-2d8f2b", "p": "pm8a975c89f5b5492a84084e61636d4ac4", "status": 200, "call_id": "59650982-a89f-4bb9-bc81-b9842394aba1", "client": "image b64 2155076 chars", "secs": 11.1}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-b4-v2r-chat_plain-0d0eb8", "p": "pm55bf723262cd4a6fbc1e903316942331", "status": 200, "call_id": "fae965d0-2d7a-4642-b59e-f31ecbdd947d", "client": "ok", "secs": 0.6}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-b4-v2r-moderation_plain-8bbc6c", "p": "pm4e82aa9005b2433994e4512bbe2d833f", "status": 200, "call_id": "fcf51574-779f-4554-8c32-349ca6acc7fa", "client": "flagged=False", "secs": 0.4}
[image_plain] {"case": "image_plain", "alias": "qa-v2-b4-v2r-image_plain-5f3a96", "p": "pmbd8a2248da5145869cbd0ed70b399820", "status": 200, "call_id": "401d405f-56c0-4420-b7c8-528ec25c8f58", "client": "image b64 2266584 chars", "secs": 13.7}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-b4-v2r-moderation_header_redaction-cbdc1f", "p": "pm1ec68fee11b0441da3b9448ea6e84781", "status": 200, "call_id": "a58a083d-f269-41a5-a1c8-e6b80ce4d1d1", "client": "flagged=False", "secs": 0.4}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-b4-v2r-image_header_redaction-7888d8", "p": "pmb7c83522ac314830af7666446cfe0251", "status": 200, "call_id": "3f2fffdd-aaed-4253-a331-64fa4b838a7e", "client": "image b64 2400888 chars", "secs": 10.6}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
responses_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
messages_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
image_nolog | 200 | image b64 2155076 chars | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2266584 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2267142 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2400888 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2401446 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```

### After, ec7a4cec7d7 (h4-v2r)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "custom_cb.handler", "v2cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21620}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases
```text
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-h4-v2r-chat_nolog-fdaf91", "p": "pm9294f5697bac466b969fd4f0f40c6b49", "status": 200, "call_id": "a3f0613b-67bc-4fea-9d1d-1bc4eaf38298", "client": "ok", "secs": 0.9}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-h4-v2r-responses_nolog-6e2b5e", "p": "pmd449cf0ad25e43c786afdb0af18b04a9", "status": 200, "call_id": "25d0a26c-7dca-4e11-9bf7-f48051b5c4cc", "client": "ok", "secs": 1.3}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-h4-v2r-messages_nolog-d990e5", "p": "pmf4b1db7abda448a28e61452cf6622aa4", "status": 200, "call_id": "c389f45a-2ec3-42a7-94bf-121570aa3e3a", "client": "ok", "secs": 1.4}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-h4-v2r-moderation_nolog-6c7d01", "p": "pm3d738362b0514764ae93668ee06bc03d", "status": 200, "call_id": "0328872b-349a-43bb-aadf-ebef2562ea85", "client": "flagged=False", "secs": 0.5}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-h4-v2r-image_nolog-b9e449", "p": "pm9d2366af09394f96bf13b810c60f9f01", "status": 200, "call_id": "e0aceecf-34c8-460c-a9fc-d615c0de3e7a", "client": "image b64 2351296 chars", "secs": 13.5}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-h4-v2r-chat_plain-17582c", "p": "pmb7c037581d06419f8805e02d1c2f69d7", "status": 200, "call_id": "d661cd32-9586-4fe1-8562-88f46d6c226f", "client": "ok", "secs": 0.6}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-h4-v2r-moderation_plain-a6768b", "p": "pm92abe4b8c26244409ed28c6f226c6232", "status": 200, "call_id": "5a17ebde-198d-4262-a937-e4ebc16b4793", "client": "flagged=False", "secs": 0.5}
[image_plain] {"case": "image_plain", "alias": "qa-v2-h4-v2r-image_plain-4af7ad", "p": "pmfd8cd86bc164441896a71af2aa3cd7cd", "status": 200, "call_id": "5a6e8938-24ed-43b2-86fb-bf4c2fd58b22", "client": "image b64 2517128 chars", "secs": 13.5}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-h4-v2r-moderation_header_redaction-89104e", "p": "pma86350a6791f454ab4315d555e950b66", "status": 200, "call_id": "6619f20d-a25d-4d55-a658-c224786190d4", "client": "flagged=False", "secs": 0.3}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-h4-v2r-image_header_redaction-d8e1b2", "p": "pm75bb013a8a1a4d4495d6c3330b82da72", "status": 200, "call_id": "80ada39e-8a8a-48e2-aec1-79b3bd5c47ca", "client": "image b64 2172272 chars", "secs": 13.7}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [['model']] | 1 | False | True | 1 | False | ['True']
responses_nolog | 200 | ok | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [[]] | 1 | False | True | 1 | False | ['True']
messages_nolog | 200 | ok | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [[]] | 1 | False | True | 1 | False | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 1 | [] | [None] | [['model']] | 1 | False | True | 1 | False | ['True']
image_nolog | 200 | image b64 2351296 chars | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [['model']] | 1 | False | True | 1 | False | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2517128 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2517686 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2172272 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2172830 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```

## unset mode, admin CustomLoggerV2 with honors_no_log

### Before, merge base 02108437a48 (b4-v2u)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "custom_cb.handler", "v2cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21621}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases
```text
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-b4-v2u-chat_nolog-9b2b5c", "p": "pme390f2ff792a4c719903281b6c1bb6ca", "status": 200, "call_id": "7b120be5-9439-4c6e-87ea-f1dd480d75e8", "client": "ok", "secs": 0.9}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-b4-v2u-responses_nolog-2e9097", "p": "pm1f5a351af232483b979914966b229879", "status": 200, "call_id": "02b88ce0-e4ac-4c02-8630-cb436de7643e", "client": "ok", "secs": 1.3}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-b4-v2u-messages_nolog-469f7d", "p": "pmf787860ccb8c40c2921342e953fd00fb", "status": 200, "call_id": "636beff5-9c00-42d1-b741-8cb1f19553f5", "client": "ok", "secs": 1.1}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-b4-v2u-moderation_nolog-f61a5b", "p": "pm9b41078bc1a144c59d17247a185fdc79", "status": 200, "call_id": "87125bfd-6bdb-40b4-8c23-e4d8de823b53", "client": "flagged=False", "secs": 0.7}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-b4-v2u-image_nolog-502d80", "p": "pme272e3cdccd04aafb17ac88a70a909e1", "status": 200, "call_id": "e51aecf7-2736-45a4-8aa3-80173ef9cac8", "client": "image b64 2322992 chars", "secs": 11.8}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-b4-v2u-chat_plain-5a19e6", "p": "pm07a9fd2404b34c0abf28aea8d5e5d1ae", "status": 200, "call_id": "6fb1b04d-fe10-4fa9-85f5-a87e22a944b2", "client": "ok", "secs": 0.6}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-b4-v2u-moderation_plain-7d94d1", "p": "pm76c2e3dd7f1e45b085f89b583a6f45ac", "status": 200, "call_id": "7de84b83-c5df-4d39-ab25-8f3385a9cb0a", "client": "flagged=False", "secs": 0.2}
[image_plain] {"case": "image_plain", "alias": "qa-v2-b4-v2u-image_plain-0c5ef8", "p": "pm37ec4fa0c73a4286844ff0d0758b8e6c", "status": 200, "call_id": "3f823c01-45a2-46af-8415-8408b042c973", "client": "image b64 2175600 chars", "secs": 10.3}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-b4-v2u-moderation_header_redaction-033ca1", "p": "pm6f640bbe9aca45ba8f28cf2b742a2351", "status": 200, "call_id": "f17dcd10-e27e-429c-8178-1df115bc01ac", "client": "flagged=False", "secs": 0.3}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-b4-v2u-image_header_redaction-46e732", "p": "pm286333eaf72c4c09a00473cbd118185f", "status": 200, "call_id": "b2bef6ff-ba4f-48e4-a46a-5cc9dad471f7", "client": "image b64 2237104 chars", "secs": 13.1}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
responses_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
messages_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
image_nolog | 200 | image b64 2322992 chars | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2175600 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2176158 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2237104 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2237662 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```

### After, ec7a4cec7d7 (h4-v2u)

```yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: ["prometheus", "generic_api", "custom_cb.handler", "v2cb.handler"]
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: 21622}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases
```text
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-h4-v2u-chat_nolog-3bc420", "p": "pm80f31a6b5fcd4039a0a561b34d996712", "status": 200, "call_id": "179231a1-67e0-4dc6-bcd8-d1f697f8d52b", "client": "ok", "secs": 0.8}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-h4-v2u-responses_nolog-8af4b0", "p": "pmb2ebdbbd4e6344a0acf00e4d92ba1f2c", "status": 200, "call_id": "ac298f0d-6cd9-4bc6-b06c-17e157ad7970", "client": "ok", "secs": 0.9}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-h4-v2u-messages_nolog-24ffcf", "p": "pm2d71840fbdd743068149b4fb33071e84", "status": 200, "call_id": "c6575918-f435-49ef-aca1-6d9daf0c08ff", "client": "ok", "secs": 1.0}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-h4-v2u-moderation_nolog-158c27", "p": "pmf8cc14105ba3447793fc038874aa96e8", "status": 200, "call_id": "445341fc-e9b1-4147-a116-bacedaa9b8df", "client": "flagged=False", "secs": 0.8}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-h4-v2u-image_nolog-9a3e9e", "p": "pmf4091d2486864725b771970d6978da29", "status": 200, "call_id": "c83d0b69-4041-4491-a4a7-38c9358ac294", "client": "image b64 2430812 chars", "secs": 11.8}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-h4-v2u-chat_plain-b3fe66", "p": "pmfe5aec00b7af45f1b5c4c3893b79ea7f", "status": 200, "call_id": "ca55bfab-9413-4d13-8880-5476a74b5d5f", "client": "ok", "secs": 0.8}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-h4-v2u-moderation_plain-b38cc7", "p": "pm2d1451dce5b648dd9081bbb28eda9ede", "status": 200, "call_id": "3f8efc8d-db84-41bb-882d-0a34503dd538", "client": "flagged=False", "secs": 0.8}
[image_plain] {"case": "image_plain", "alias": "qa-v2-h4-v2u-image_plain-ce9de2", "p": "pmc4f97c6b1ef74291a61d8a63d48fd56e", "status": 200, "call_id": "c21e00c2-c997-4c90-b7ec-56fde4ccba8d", "client": "image b64 2356224 chars", "secs": 10.6}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-h4-v2u-moderation_header_redaction-efa88a", "p": "pm326167861bac4f8cb1db6c1f5f9a9763", "status": 200, "call_id": "d2fa9865-c239-495e-8fec-896d5575438d", "client": "flagged=False", "secs": 0.6}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-h4-v2u-image_header_redaction-d73e73", "p": "pm16a66e775f804666984b3434937687f8", "status": 200, "call_id": "d7131b37-a5a6-4333-a885-636ae1476ede", "client": "image b64 2397124 chars", "secs": 11.7}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
responses_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
messages_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
image_nolog | 200 | image b64 2430812 chars | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2356224 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2356782 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2397124 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2397682 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```

