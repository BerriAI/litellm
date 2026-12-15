# /qa round 5 raw output, PR 58679

Before is the merge base 02108437a48, After is 0e12dd14f0203e98e4d4e94b6aaab889b545225f. Every proxy ran on the shared GCP VM with `--num_workers 2`, its own Postgres database and Redis cache, and real OpenAI calls. The base and head proxy of each pair ran at the same time, except burst4 and burst5, which ran one leg at a time in the order head, base, head, base. Rig virtual keys and the rig master key are masked. Each driver section starts with the command line the runner printed from the string it ran.

## Startup with a mistyped `no_log_mode`

### Before, 02108437a48

```text
--- config.yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  no_log_mode: Redact
general_settings:
  master_key: sk-<rig master key>
$ litellm --config config.yaml --port 21690 --num_workers 2
--- proxy state after start: ready
--- last lines of the proxy's output
#------------------------------------------------------------#
 Thank you for using LiteLLM! - Krrish & Ishaan
Give Feedback / Get Help: https://github.com/BerriAI/litellm/issues/new
06:31:57 - LiteLLM Proxy:WARNING: login_throttle.py:115 - Running 2 workers but Redis is not configured. Failed Admin UI sign-in attempts are counted per worker, so the effective limits are 2 times the configured values. Configure Redis to share one count across workers.
06:31:57 - LiteLLM Proxy:WARNING: login_throttle.py:126 - trusted_proxy_ranges is not set or not a valid list of ranges, so failed Admin UI sign-in attempts are limited per source address and username only. Set it to the address ranges of the proxies in front of LiteLLM, or to an empty list when clients connect directly, to also limit each source address across usernames.
LiteLLM: Proxy initialized with Config, Set models:
    gpt-mini
06:31:58 - LiteLLM Proxy:WARNING: proxy_server.py:2315 - gc.freeze pinned 2840960 startup objects
INFO:     Application startup complete.
06:31:58 - LiteLLM Proxy:WARNING: proxy_server.py:2315 - gc.freeze pinned 2840960 startup objects
INFO:     Application startup complete.
INFO:     127.0.0.1:44510 - "GET /health/readiness HTTP/1.1" 200 OK
$ curl -s localhost:21690/v1/chat/completions -H 'Authorization: Bearer sk-<rig master key>' -d '{"model":"gpt-mini","messages":[{"role":"user","content":"Reply with the word ok."}],"no-log":true}'
HTTP 200
answer: ok
$ curl -s localhost:21690/v1/chat/completions -H 'Authorization: Bearer sk-<rig master key>' -d '{"model":"gpt-mini","messages":[{"role":"user","content":"Reply with the word ok."}]}'
HTTP 200
answer: ok
leftover processes on port 21690: 0
cvm exit=0
```

### After, 0e12dd14f02

```text
--- config.yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  no_log_mode: Redact
general_settings:
  master_key: sk-<rig master key>
$ litellm --config config.yaml --port 21693 --num_workers 2
--- proxy state after start: exited with status 0
--- last lines of the proxy's output
  File "/home/yucheng_berri_ai/w/lit11195-audit-6f569d51/.venv/lib/python3.12/site-packages/pydantic/type_adapter.py", line 441, in validate_python
    return self.validator.validate_python(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
pydantic_core._pydantic_core.ValidationError: 1 validation error for literal['skip','redact']
  Input should be 'skip' or 'redact' [type=literal_error, input_value='Redact', input_type=str]
    For further information visit https://errors.pydantic.dev/2.13/v/literal_error
ERROR:    Application startup failed. Exiting.
INFO:     Waiting for child process [1741931]
ERROR:    Child process [1741931] failed to start, stopping the parent process.
INFO:     Waiting for child process [1741931]
INFO:     Waiting for child process [1741932]
INFO:     Stopping parent process [1740086]
leftover processes on port 21693: 0
--- config.yaml
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  no_log_mode: skip
general_settings:
  master_key: sk-<rig master key>
$ litellm --config config.yaml --port 21696 --num_workers 2
--- proxy state after start: ready
--- last lines of the proxy's output
06:32:44 - LiteLLM Proxy:WARNING: login_throttle.py:126 - trusted_proxy_ranges is not set or not a valid list of ranges, so failed Admin UI sign-in attempts are limited per source address and username only. Set it to the address ranges of the proxies in front of LiteLLM, or to an empty list when clients connect directly, to also limit each source address across usernames.
LiteLLM: Proxy initialized with Config, Set models:
    gpt-mini
06:32:44 - LiteLLM Proxy:WARNING: login_throttle.py:115 - Running 2 workers but Redis is not configured. Failed Admin UI sign-in attempts are counted per worker, so the effective limits are 2 times the configured values. Configure Redis to share one count across workers.
06:32:44 - LiteLLM Proxy:WARNING: login_throttle.py:126 - trusted_proxy_ranges is not set or not a valid list of ranges, so failed Admin UI sign-in attempts are limited per source address and username only. Set it to the address ranges of the proxies in front of LiteLLM, or to an empty list when clients connect directly, to also limit each source address across usernames.
LiteLLM: Proxy initialized with Config, Set models:
    gpt-mini
06:32:45 - LiteLLM Proxy:WARNING: proxy_server.py:2315 - gc.freeze pinned 2841017 startup objects
INFO:     Application startup complete.
06:32:45 - LiteLLM Proxy:WARNING: proxy_server.py:2315 - gc.freeze pinned 2841017 startup objects
INFO:     Application startup complete.
INFO:     127.0.0.1:34918 - "GET /health/readiness HTTP/1.1" 200 OK
$ curl -s localhost:21696/v1/chat/completions -H 'Authorization: Bearer sk-<rig master key>' -d '{"model":"gpt-mini","messages":[{"role":"user","content":"Reply with the word ok."}],"no-log":true}'
HTTP 200
answer: ok
$ curl -s localhost:21696/v1/chat/completions -H 'Authorization: Bearer sk-<rig master key>' -d '{"model":"gpt-mini","messages":[{"role":"user","content":"Reply with the word ok."}]}'
HTTP 200
answer: ok
leftover processes on port 21696: 0
cvm exit=0
```

### Exit status probes (head with 1 worker, then an unrelated bad callback on base and head with 2 workers)

```text
--- litellm_settings line: no_log_mode: Redact, 1 worker(s)
proxy state: exited with status 3
pydantic_core._pydantic_core.ValidationError: 1 validation error for literal['skip','redact']
  Input should be 'skip' or 'redact' [type=literal_error, input_value='Redact', input_type=str]
    For further information visit https://errors.pydantic.dev/2.13/v/literal_error
ERROR:    Application startup failed. Exiting.
leftover processes on port 21693: 0
--- litellm_settings line: callbacks: ["no_such_module.handler"], 2 worker(s)
proxy state: exited with status 0
ModuleNotFoundError: No module named 'no_such_module'
    raise ImportError(f"Could not import {instance_name} from {module_name}") from e
ImportError: Could not import handler from no_such_module
ERROR:    Application startup failed. Exiting.
leftover processes on port 21690: 0
--- litellm_settings line: callbacks: ["no_such_module.handler"], 2 worker(s)
proxy state: exited with status 0
ModuleNotFoundError: No module named 'no_such_module'
    raise ImportError(f"Could not import {instance_name} from {module_name}") from e
ImportError: Could not import handler from no_such_module
ERROR:    Application startup failed. Exiting.
leftover processes on port 21693: 0
```

## `no_log_mode: redact`, OTel default logger, admin custom callback

### Before, merge base 02108437a48 (b5-redact-main)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21604}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cb_cases

```text
$ python -I /tmp/lit11195-qa-cb_cases.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/cb_cases.json
[chat_nolog] {"case": "chat_nolog", "call_id": "7675b97a-355f-43ad-9b01-5727ba2adccb", "p": "pm14b720d57a4d4a19997787e3ba9861fc", "u": "rqucjuqzfsgwya", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "b434f9be-6d26-4af5-9dc2-cc4b5e7f822c", "p": "pm9d61155a24b54ece8d97b58298257f59", "u": "rqdathcquxcvqr", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "241a5734-ceea-4d36-bab3-63aa2ac12a56", "p": "pmdf97ab32d15144b5afe687824b4189e2", "u": "rqgxoytjpljqtu", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "1608efc2-fe19-48b8-b103-919345a7e5bb", "p": "pmae586ea156cb4687bbe447a7fdc48258", "u": "rqmcbdjcqpaboc", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "6332ebec-df3e-4949-a288-3ce9bd2541ff", "p": "pm93867bdefb3f44ee97eac503953b772e", "u": "rqvpsjdqfjrcum", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "5a11a2f4-1967-4613-9f3e-ca2fdd30109c", "p": "pmdbc31b3d9d774c16a627e80a3dab07e7", "u": "rqojrpxthpzkgd", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "e55599bc-79d2-445f-87c8-5ebe6fe1e4eb", "p": "pm25a7d8459328424aba020d18ebf58591", "u": "rqarxrzmcevgph", "status": 200, "answer_ok": true}
[tool_call_nolog_stream] {"case": "tool_call_nolog_stream", "call_id": "a15df220-86bd-48a9-96ee-22f593b850c9", "p": "pm7c6a2fbf90ba48e89d718d035f65b529", "u": "rqcxwotrfcnklw", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "18d49f39-4213-454b-8eb7-e4a143533bb7", "p": "pma4ac3989d3f647fdad4382744f40a322", "u": "rqpwjgcyollurn", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "9f55be6a-2c99-4f92-a1e7-033cf3733c70", "p": "pm52f3d6dbae6a46d8aecdb89387dcadf9", "u": "rqjxzttwmcabuv", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "73c9473a-7155-4da6-be74-d7447d32f14f", "p": "pm2b528f95073144479f09255691c54f97", "u": "rqtguhqtptgzxu", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "81119f14-9fb7-41e7-8c2e-2efe1816ff3d", "p": "pm3b23d04a1c89473d99090d6e3ffa6d4e", "u": "rqybgkvoabzzkg", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "d78227af-6a09-4596-9fcc-ca0c28f936e6", "p": "pmfe89cc2fe32f4f768267687bec251cbb", "u": "rqexodfxbfoxqj", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "dd26bace-128f-4b80-9061-23efc3331efb", "p": "pmfab0998474194a72b54085d2a7dcd630", "u": "rqzwpntzewlpym", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "25662147-3191-483c-a389-50dd907575e9", "p": "pm672f90b5a5a14d8a9adc81ad7556d230", "u": "rqibeglrfqfojs", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "f0110d22-f79f-4ace-b16d-848fde5c2b14", "p": "pmd9b043e932bd407081d308db34220661", "u": "rqmykdgtjimjdi", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "9c31d5ac-7a7c-4707-a6ce-42132e459d96", "p": "pmb82bec200bc5451693ec595bc23c5513", "u": "rqaymymwfsbhvc", "status": 200, "answer_ok": true}
[responses_plain_stream] {"case": "responses_plain_stream", "call_id": "5cc76ed8-9b64-4afe-9fe2-de5949f580e7", "p": "pmd34c0fd17ecf48ab9130419b3ed00240", "u": "rqugrfkrfxrbsk", "status": 200, "answer_ok": true}
[messages_plain_stream] {"case": "messages_plain_stream", "call_id": "e89452ce-0597-4ff5-a9bb-abedc5a95cb9", "p": "pm3788333ee4f944a09fb942cedaaf832c", "u": "rqjobazyrlczes", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | provider_request | raw_request_copy | metadata_raw_request | served_output_texts | original_response | tokens | cost
chat_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_provider_400 | 400 | None | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args'] | ['original_response'] | ['2 keys, all kept'] | [None] | [None] | [None] | ['<str, 692 chars>'] | [58] | [8.1e-05]
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 71 chars>'] | [55] | [8.25e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | ['0 keys, all kept'] | [None] | [None] | [None] | ['<str, 2574 chars>'] | [62] | [9.15e-05]
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | ['5 keys, all kept'] | [None] | [None] | [None] | [None] | [56] | [8.7e-05]
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [56] | [8.325e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['2 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 692 chars>'] | [57] | [8.025e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 75 chars>'] | [53] | [7.725000000000001e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['0 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 2575 chars>'] | [53] | [8.1e-05]
responses_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'standard_logging_object'] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [57] | [8.400000000000001e-05]
messages_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['5 keys, all kept'] | [None] | [None] | ['tuple'] | [None] | [54] | [7.8e-05]
```

#### cases

```text
$ python -I /tmp/lit11195-qa-cases.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/cases.json
[chat_nolog] {"status": 200, "answer": "rqapnzprlyblvk", "response_id": "chatcmpl-EvGUqH5ILujYks0dWnIj9a54xZRF5", "call_id": "a65ece64-cdf4-4a6e-8502-385c6c68b77e", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[chat_nolog_stream] {"status": 200, "answer": "rqtnuhkoqzpcgg"}
[responses_nolog_stream] {"status": 200, "answer": "rqwzzgffcslctm", "response_id": "resp_0fsJ23H9BhyGCy5b3x55o9KlENSbwulZht9IGm7asj6cxEp6spWAwbwSimm94KFc6371XiOPOFJILTHNIwBW_OonjL8rHmuWDoblYnyYxtPMq6Kxb18COgGraCEmN_1R__2F12gJ0tLS2HqS-lf6OmeriN34wou9eVC_iu1ul3U7BzfNnjOwyFSzNI1Bml2Np0zBNisQrQrjxwcCRDkvlYnRgCkgzskehikJnoPzK2Y-MZre8AxQbTYCEugFlIp153Ly4-G9IsetrKnITJj_bFaS2WsjdggNqaOwTw1gCJyVRCOyuOUmSJTWvGlkLvad-7NvGjBPClzU03G
[messages_nolog_stream] {"status": 200, "answer": "rqrpyimuiwgqyy", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 49, "output_tokens": 12, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqladhxoaylauo\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqladhxoaylauo\\\"}\"]", "call_id": "50a17ab6-2a16-4e46-9e9b-34027bc80f83", "tool_desc_marker": "tdefc975b8936e41d9ac1659cfa12ecd5e"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqpbqzojpihvets\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqpbqzojpihvets\\\"}\"]", "call_id": "e6bf4f60-ae45-4114-8cc3-6c7b84eca2d0", "tool_desc_marker": "tdefc975b8936e41d9ac1659cfa12ecd5e"}
[team_key_nolog] {"status": 200, "answer": "rqwvozuifkobbr", "response_id": "chatcmpl-EvGUunfdmeNDngzFB1pGlkigWY7Vp", "call_id": "9060b815-5552-42ac-8587-1feb0222d30a", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rqiojrcekbhdtz", "response_id": "chatcmpl-EvGUvRdMouNBvvllYbXnEK4oMfyjW", "call_id": "528c0fc2-f877-4aba-915f-e1e7f939fcac", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rqiojrcekbhdtz", "response_id": "chatcmpl-EvGUzLC28BNn7nXKVzYBhCcXrNopF", "call_id": "707960e9-d967-493a-b3f6-fbcc6440b793", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rqiojrcekbhdtz", "response_id": "chatcmpl-EvGUziYTBbvyuCbusTPv5DlPEqaQB", "call_id": "02f36dcb-5434-4fdf-b096-c48ec05aa029", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rqyxjlsuztzhfw", "response_id": "chatcmpl-EvGV08xMsiYEqcGOFjfJAJmSbC3m1", "call_id": "ea309cc1-130b-4278-95ce-028c9ec7925e", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rqyxjlsuztzhfw", "response_id": "chatcmpl-EvGV4ff05Nj04e9PwMBbpsXASZ30E", "call_id": "75eb9d8a-4230-473a-b701-1913c0a594cb", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[followup_native_nolog] {"status": [200, 200], "answer": "rqfglcfpswfmab", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 200], "answer": "rqxmfkbvicyizw", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqdjxttjdwukyj", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
chat_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
responses_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
messages_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.0002475 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_miss | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_hit_after_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 7.8e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.55e-05 | True | True | True | 1 | True | True | False | ['None']
cache_nolog_hit_after_plain | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
followup_native_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUqH5ILujYks0dWnIj9a54xZRF5", "spend": 7.875e-05, "call_id": "a65ece64-cdf4-4a6e-8502-385c6c68b77e", "spend_request_ids": ["chatcmpl-EvGUqH5ILujYks0dWnIj9a54xZRF5"]}
chat_nolog_stream {"spend": 9e-05, "spend_request_ids": ["chatcmpl-EvGUrQjT5z3afb1BYWu7PpVwWYzt6"]}
responses_nolog_stream {"response_id": "resp_0fsJ23H9BhyGCy5b3x55o9KlENSbwulZht9IGm7asj6cxEp6spWAwbwSimm94KFc6371XiOPOFJILTHNIwBW_OonjL8rHmuWDoblYnyYxtPMq6Kxb18COgGraCEmN_1R__2F12gJ0tLS2HqS-lf6OmeriN34wou9eVC_iu1ul3U7BzfNnjOwyFSzNI1Bml2Np0zBNisQrQrjxwcCRDkvlYnRgCkgzskehikJnoPzK2Y-MZre8AxQbTYCEugFlIp153Ly4-G9IsetrKnITJj_bFaS2WsjdggNqaOwTw1gCJyVRCOyuOUmSJTWvGlkLvad-7NvGjBPClzU03GIdy-hTQyaP_iYub35rHCNybYFMc7eG6yG0xs0Z6PnATMHRx8UwjCos7z7H7okr_Nv-wP9kY3F-0KkquAJ7Sz3OzTQ2Gp4G4dZQcyu25p_VEdHHK2FCDTG7jdpxw0vQ9yhSD5NlZwPtoOT1le-6hLsJnPcVtY1wTA_C_hAMCVuFLzY7KKgTOq9V3D-Rn-hJTRWRiQyJOQE1SAzaXs=", "spend": 9.6e-05, "spend_reques
messages_nolog_stream {"spend": 9.075e-05, "spend_request_ids": ["msg_4d4a5cc4-0f8c-4475-9cc9-98e940fe981a"]}
tool_call_nolog {"sink_tool_desc": false, "spend": 0.00024, "call_id": "50a17ab6-2a16-4e46-9e9b-34027bc80f83", "spend_request_ids": ["chatcmpl-EvGUtE97d0q2v3Vi6coqzlRNiuh1j"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.0002475, "call_id": "e6bf4f60-ae45-4114-8cc3-6c7b84eca2d0", "spend_request_ids": ["chatcmpl-EvGUtClgczPEye0kwot45IiiEcfWc"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUunfdmeNDngzFB1pGlkigWY7Vp", "team_spend": 8.1e-05, "spend": 8.1e-05, "call_id": "9060b815-5552-42ac-8587-1feb0222d30a", "spend_request_ids": ["chatcmpl-EvGUunfdmeNDngzFB1pGlkigWY7Vp"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvGUvRdMouNBvvllYbXnEK4oMfyjW", "spend": 7.8e-05, "call_id": "528c0fc2-f877-4aba-915f-e1e7f939fcac", "spend_request_ids": ["chatcmpl-EvGUvRdMouNBvvllYbXnEK4oMfyjW"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUzLC28BNn7nXKVzYBhCcXrNopF", "spend": 8.25e-05, "call_id": "707960e9-d967-493a-b3f6-fbcc6440b793", "spend_request_ids": ["chatcmpl-EvGUzLC28BNn7nXKVzYBhCcXrNopF"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUziYTBbvyuCbusTPv5DlPEqaQB", "spend": 7.8e-05, "call_id": "02f36dcb-5434-4fdf-b096-c48ec05aa029", "spend_request_ids": ["chatcmpl-EvGUziYTBbvyuCbusTPv5DlPEqaQB"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvGV08xMsiYEqcGOFjfJAJmSbC3m1", "spend": 8.55e-05, "call_id": "ea309cc1-130b-4278-95ce-028c9ec7925e", "spend_request_ids": ["chatcmpl-EvGV08xMsiYEqcGOFjfJAJmSbC3m1"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvGV4ff05Nj04e9PwMBbpsXASZ30E", "spend": 8.55e-05, "call_id": "75eb9d8a-4230-473a-b701-1913c0a594cb", "spend_request_ids": ["chatcmpl-EvGV4ff05Nj04e9PwMBbpsXASZ30E"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.000198, "spend_request_ids": ["resp_MVdUKU78yN8Jyy9Jo9OVvIQVOm0V_uAei5ItX-ab1N947QPkfSCGettLp7HTeFDljpBKm1ZVshqlh9mZsfaay5Ey992AtmNeaBLRMAqYhtWlpOww0BDPQx1t6WKfusbxey3l9KYuALb4Oza4iV6MU7i7BFbFhXvHlAztv-17MGYqZ9_xtqVarWAqDdBO9JwQV6-WBenzU5tlzeKec1PI6ORaVTzXfPahoUpJP0n4YEoThw5Yf0YLqsS_TuVV1vvdj0nrZdgfSK_QV4RwCcSzp_KaqDEdGSWjKARkk7qnsrnG8qH1y56O1jJ52BD327PcxXAhUUiHAtUjEQvIubmRHxHbc9dkORni0t_jgmrhBG0xHkQz0bTQkv0lpdVyWX14vy8z9MiFb6NYzdsioDQkZo4ZBcqRl9EdKFYrQxeZ6-ZEF6SIqf5KBnj0UQRC-VwKLIQUUiw2JSynhG6q5Uw-SrVmsdJm4PdViy3MEqD7yeKUfN4IYRkHX_aUqPT
followup_chat_route_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvGVN2aAOYXfdpdihmoi4UtQOhBdS", "chatcmpl-EvGVEesA7F9JbI83M6sJFrokdgFux"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvGVWrJiMiWmPrPAOHAKOmq4wV2ej", "chatcmpl-EvGVOkUikGozic1Flhfrn4LqDFxRE"]}
```

#### cases2

```text
$ python -I /tmp/lit11195-qa-cases2.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/cases2.json
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-b5-redact-main-cache_seq_a-6731be", "key": "sk-<rig virtual key>", "prompt_marker": "pm54e80b740f5c4b229bdf680020f29b4d", "answer_marker": "rqpkdpvjbdlpeh", "status": 200, "answer": "rqpkdpvjbdlpeh", "response_id": "chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zm
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-b5-redact-main-cache_seq_a-6731be", "key": "sk-<rig virtual key>", "prompt_marker": "pm54e80b740f5c4b229bdf680020f29b4d", "answer_marker": "rqpkdpvjbdlpeh", "status": 200, "answer": "rqpkdpvjbdlpeh", "response_id": "chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmj
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-b5-redact-main-cache_seq_a-6731be", "key": "sk-<rig virtual key>", "prompt_marker": "pm54e80b740f5c4b229bdf680020f29b4d", "answer_marker": "rqpkdpvjbdlpeh", "status": 200, "answer": "rqpkdpvjbdlpeh", "response_id": "chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmj
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-b5-redact-main-cache_seq_b-4a6cb9", "key": "sk-<rig virtual key>", "prompt_marker": "pm72908655862a41048f7a3e19a3490065", "answer_marker": "rqvpojlwzqimcl", "status": 200, "answer": "rqvpojlwzqimcl", "response_id": "chatcmpl-EvGWCImI8vrldRcDpMhHNNBt
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-b5-redact-main-cache_seq_b-4a6cb9", "key": "sk-<rig virtual key>", "prompt_marker": "pm72908655862a41048f7a3e19a3490065", "answer_marker": "rqvpojlwzqimcl", "status": 200, "answer": "rqvpojlwzqimcl", "response_id": "chatcmpl-EvGWCImI8vrldRcDpMhHNNBtV
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-b5-redact-main-followup_chat_route_header-cb8344", "key": "sk-<rig virtual key>", "prompt_marker": "pm9db3190304c041f3b696b3fbbd69ea2d", "answer_marker": "rqpdlbclheqked", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_1777Dka9Li9vNu2ImTybWQgiVXwxgXLBKibv4_dEz
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | True | chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmju7Sb | False | 0 | False | False | False | []
cache_a2_nolog_hit | 200 | True | chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmju7Sb | True | 0 | False | False | False | []
cache_a3_plain_hit | 200 | True | chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmju7Sb | True | 1 | True | True | False | [True]
cache_b1_plain_miss | 200 | True | chatcmpl-EvGWCImI8vrldRcDpMhHNNBtVwgAH | False | 1 | True | True | False | [None]
cache_b2_nolog_hit | 200 | True | chatcmpl-EvGWCImI8vrldRcDpMhHNNBtVwgAH | True | 0 | False | False | False | []
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-b5-redact-main-cache_seq_a-6731be [{"request_id": "chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmju7Sb", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmju7Sb_cache_hit1797316894.6152933", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvGW3voNiPIQP6DTHDTbZ1Zmju7Sb_cache_hit1797316897.6438231", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": null}]
spend rows for qa2-b5-redact-main-cache_seq_b-4a6cb9 [{"request_id": "chatcmpl-EvGWCImI8vrldRcDpMhHNNBtVwgAH", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvGWCImI8vrldRcDpMhHNNBtVwgAH_cache_hit1797316904.3703742", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}]
spend rows for qa2-b5-redact-main-followup_chat_route_header-cb8344 [{"request_id": "chatcmpl-EvGWJ1vHRbOXcj2qqHYvSbmoYCbEP", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "017bd4c6-9d30-43e7-8a5e-75dcff28ec0d", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_1777Dka9Li9vNu2ImTybWQgiVXwxgXLBKibv4_dEzeIP_M7ndWFML4fntfCZJNa0vZjDtwonhSwdd4ax5dfFpdMQbNSeUHY4ehEQ0jFBl4W67ZzMMKceYkvp0cHxc
```

#### burst

```text
$ python -I /tmp/lit11195-qa-burst.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/burst.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 37,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 50,
  "p50_s": 70.3,
  "max_s": 120.18
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 35,
  "sink_events": 35,
  "sink_prompt": 35,
  "spend_prompt": 50,
  "p50_s": 70.44,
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
  "p50_s": 1.05,
  "max_s": 1.24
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
  "p50_s": 1.2,
  "max_s": 1.38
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
  "p50_s": 0.75,
  "max_s": 0.92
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
  "p50_s": 0.84,
  "max_s": 0.92
 },
 "burst_wall_secs": 120.21,
 "outage_wall_secs": 1.39,
 "recovery_wall_secs": 0.92,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

#### burst2

```text
$ python -I /tmp/lit11195-qa-burst2.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/burst2.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 48,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 50,
  "p50_s": 2.67,
  "max_s": 120.15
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
  "p50_s": 2.53,
  "max_s": 70.72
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
  "p50_s": 0.91,
  "max_s": 1.22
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
  "p50_s": 1.12,
  "max_s": 1.58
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
  "p50_s": 0.69,
  "max_s": 0.74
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
  "p50_s": 0.71,
  "max_s": 0.92
 },
 "burst_wall_secs": 120.18,
 "outage_wall_secs": 1.59,
 "recovery_wall_secs": 0.93,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

#### burst3

```text
$ python -I /tmp/lit11195-qa-burst3.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/burst3.json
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
  "p50_s": 70.66,
  "max_s": 120.22
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 49,
  "sink_events": 49,
  "sink_prompt": 49,
  "spend_prompt": 50,
  "p50_s": 2.05,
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
  "p50_s": 1.2,
  "max_s": 1.37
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
  "p50_s": 1.14,
  "max_s": 1.35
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
  "p50_s": 0.67,
  "max_s": 0.79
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
  "p50_s": 0.72,
  "max_s": 0.82
 },
 "burst_wall_secs": 120.24,
 "outage_wall_secs": 1.38,
 "recovery_wall_secs": 0.82,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

#### burst4

```text
$ python -I /tmp/lit11195-qa-burst4.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/burst4.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200"
  ],
  "client_ok": 50,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 50,
  "p50_s": 22.13,
  "max_s": 38.95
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
  "p50_s": 22.06,
  "max_s": 38.75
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
  "p50_s": 0.96,
  "max_s": 1.33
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
  "p50_s": 0.91,
  "max_s": 1.91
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
  "p50_s": 0.87,
  "max_s": 0.88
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
  "p50_s": 0.87,
  "max_s": 0.97
 },
 "burst_wall_secs": 38.98,
 "outage_wall_secs": 1.92,
 "recovery_wall_secs": 0.97,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

#### burst5

```text
$ python -I /tmp/lit11195-qa-burst5.py 21603 b5-redact-main /tmp/lit11195-qa-b5-redact-main/burst5.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200"
  ],
  "client_ok": 50,
  "sink_events": 0,
  "sink_prompt": 0,
  "spend_prompt": 50,
  "p50_s": 3.41,
  "max_s": 3.93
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
  "p50_s": 3.34,
  "max_s": 3.63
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
  "p50_s": 0.79,
  "max_s": 0.99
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
  "p50_s": 0.98,
  "max_s": 1.15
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
  "p50_s": 0.79,
  "max_s": 0.9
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
  "p50_s": 0.78,
  "max_s": 0.83
 },
 "burst_wall_secs": 3.97,
 "outage_wall_secs": 1.16,
 "recovery_wall_secs": 0.9,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 50.0,
 "prom_requests_outage_key": 15.0,
 "proxy_alive": true
}
```

### After, 0e12dd14f02 (h5-redact-main)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21624}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cb_cases

```text
$ python -I /tmp/lit11195-qa-cb_cases.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/cb_cases.json
[chat_nolog] {"case": "chat_nolog", "call_id": "43105274-7164-4e33-9ce9-8a4b9f2d5e30", "p": "pmee5b633eec0843fb8788283684f551b0", "u": "rqivqmnsriuape", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "19aaefb0-ec03-4b11-8765-5c3ad318a9ca", "p": "pm40be7e83876d476a846849aacb4de401", "u": "rqlnfkkfdrbupu", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "b7ba6ee9-5aa2-4d5a-ac61-0cae0ad7ded7", "p": "pm80fcf587ee5a44abac02c765ea054b82", "u": "rqiuahdtofnxfv", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "99da9c6a-1e42-4c72-b52a-b0ac413df4dd", "p": "pm57b72e31953b45188a6ff4b6aac78031", "u": "rqkuqhefxurchv", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "6da60cd1-4636-4b7d-b0bd-d055f7b5eb8c", "p": "pm616fef3a20464e649c1c1682c98e5daf", "u": "rqbjflkgrhijox", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "676e1134-7dc5-4e78-a1f3-a76e28ae8654", "p": "pm82a166f660c7498da2716a5e0116fbda", "u": "rqclgyqyqoowex", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "cfe4fe3c-09b0-4eee-9427-54a24956a2cd", "p": "pm16f47b2a9adf4daaa572a76470059aa1", "u": "rqzqejaffrhjkd", "status": 200, "answer_ok": true}
[tool_call_nolog_stream] {"case": "tool_call_nolog_stream", "call_id": "38ee0e85-d43b-4983-afe1-9beb61e99044", "p": "pm03f4a79774044e91857944cff553723a", "u": "rqclhmiuivmpsf", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "68ea560b-e69c-4e6d-b7b3-446c4a66ff2a", "p": "pm3137a31e376b46829077b145262f9009", "u": "rqxhmbiagdmqwu", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "66a9cd9c-0bb4-4986-9828-16af78cffe47", "p": "pm3d33f1780acb45839c768cd600b0127e", "u": "rqexbebdtczbga", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "e86d6289-9ec3-43a5-b570-3057dfa0268b", "p": "pm8407f3b46a374796909655c1f793ef5d", "u": "rqaypfsdchphlj", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "b77a0915-98d6-426b-a9f9-8b8437dd86bb", "p": "pmf25f42f29fca420096af5b1dbc368589", "u": "rqwczuztvzegsz", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "9420c6f4-49eb-47b5-96ee-c4de86020b68", "p": "pm542e099cf0eb4e92ba307ed2793a2b27", "u": "rqthgalpbbdewr", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "6e8126c1-b2de-4bb3-935f-087e44304034", "p": "pm018a26e3837349c691a9afc6f99ab7cc", "u": "rqckfkgfcotdfm", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "7b19cc4a-d26a-4077-a2c2-e94dad0029e0", "p": "pm9cdc471526d043529ccbe2d72642c01a", "u": "rqseywvazbtiic", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "25153c4b-2175-464d-ad0b-b11a561dfa12", "p": "pm04d425029d704172897f749c188e4540", "u": "rqzislszvfrtvx", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "0c7d64ee-ab0f-4c29-bc11-91424e82d519", "p": "pm8f8d286d541946a9bae17d0ff3a6ac85", "u": "rqflmfxijyvzct", "status": 200, "answer_ok": true}
[responses_plain_stream] {"case": "responses_plain_stream", "call_id": "d6d9f460-f53d-405d-96a0-53548d24022c", "p": "pm103615a83e9a409186eaad7721841b56", "u": "rqzcqdgxkxwwzp", "status": 200, "answer_ok": true}
[messages_plain_stream] {"case": "messages_plain_stream", "call_id": "46a50398-b07c-4d24-8506-3be8c66079d4", "p": "pm7fec4ab82d3c479c818861f4c89b744b", "u": "rqvpskqryldchf", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | provider_request | raw_request_copy | metadata_raw_request | served_output_texts | original_response | tokens | cost
chat_nolog | 200 | True | 1 | ['success'] | [] | [] | ["2 keys, kept ['model']"] | [None] | [None] | [None] | ['redacted-by-litellm'] | [54] | [7.8e-05]
chat_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["4 keys, kept ['model']"] | [None] | [None] | [None] | ['redacted-by-litellm'] | [55] | [8.25e-05]
responses_nolog | 200 | True | 1 | ['success'] | [] | [] | ['0 keys, all kept'] | [None] | [None] | [None] | ['redacted-by-litellm'] | [55] | [8.25e-05]
responses_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["3 keys, kept ['model']"] | [None] | [None] | [None] | [None] | [57] | [8.400000000000001e-05]
messages_nolog | 200 | True | 1 | ['success'] | [] | [] | ['0 keys, all kept'] | [None] | [None] | [None] | ['redacted-by-litellm'] | [59] | [8.925e-05]
messages_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["5 keys, kept ['model']"] | [None] | [None] | [None] | [None] | [58] | [8.475e-05]
tool_call_nolog | 200 | True | 1 | ['success'] | [] | [] | ["4 keys, kept ['model', 'tool_choice', 'tools']"] | [None] | [None] | [None] | ['redacted-by-litellm'] | [187] | [0.00023024999999999999]
tool_call_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["6 keys, kept ['model', 'tool_choice', 'tools']"] | [None] | [None] | [None] | ['redacted-by-litellm'] | [184] | [0.00023175]
chat_nolog_provider_400 | 400 | None | 1 | ['failure'] | [] | [] | ["3 keys, kept ['model']"] | [None] | [None] | [None] | [None] | [0] | [0.0]
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args'] | ['original_response'] | ['2 keys, all kept'] | [None] | [None] | [None] | ['<str, 692 chars>'] | [56] | [7.950000000000001e-05]
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 71 chars>'] | [57] | [8.400000000000001e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | ['0 keys, all kept'] | [None] | [None] | [None] | ['<str, 2574 chars>'] | [56] | [8.325e-05]
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | ['5 keys, all kept'] | [None] | [None] | ['tuple'] | [None] | [56] | [8.325e-05]
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [59] | [8.925e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['2 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 692 chars>'] | [55] | [8.25e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 71 chars>'] | [54] | [8.175000000000001e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['0 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 2575 chars>'] | [61] | [9.075e-05]
responses_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'standard_logging_object'] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [57] | [8.400000000000001e-05]
messages_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['5 keys, all kept'] | [None] | [None] | ['tuple'] | [None] | [58] | [8.85e-05]
```

#### cases

```text
$ python -I /tmp/lit11195-qa-cases.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/cases.json
[chat_nolog] {"status": 200, "answer": "rqwgprzcjuzqmy", "response_id": "chatcmpl-EvGUplrGYJuYkUHHndam6OMypbiHW", "call_id": "cac94892-add2-4f5f-87fd-fa342080367d", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[chat_nolog_stream] {"status": 200, "answer": "rqhmwkbhhowapj"}
[responses_nolog_stream] {"status": 200, "answer": "rqnhkyxyfkgknh", "response_id": "resp_C5CdZDrM3QnoRjIh92r24ysCb8f7wagKYJep24FIp6rEBy64RPVRlHJzkmNIC7a9Z38mHYKUuzKn6av54v40KBL99gtHCNADrtbgEzt7EyHK4Dm70f1FJkTworUQpTeYWKg_PI9a-ZYaGxmDXcYIv4_a0Hhoicty6z8p-BwlRF-xga3azeL_JDvNGyxKCqutyxCGI2oLJzEqxe8fz96xqfw4XFCidBJ4XSMgP6D1geTvwK5acP27_pogjABWCtdr17ortE3_9ikkpAGPBFKWVsykDfwrDP7Bhp3CkVFDniX1_X8fCbJnpWeU6A0WhEoQyzirKaORgj4IPfd
[messages_nolog_stream] {"status": 200, "answer": "rqjeunbudfzeaf", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 45, "output_tokens": 10, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqafzkmlsmfffj\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqafzkmlsmfffj\\\"}\"]", "call_id": "c1955c99-6e4c-44e1-8320-ba777cf38536", "tool_desc_marker": "td722c86018ca04ddbaa196ecd669bd036"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqbarzmlktpmqu\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqbarzmlktpmqu\\\"}\"]", "call_id": "c8dbf6ef-8960-48ef-8d5d-601e3ad1d97d", "tool_desc_marker": "td722c86018ca04ddbaa196ecd669bd036"}
[team_key_nolog] {"status": 200, "answer": "rqxdyzcvglsbyp", "response_id": "chatcmpl-EvGUutdqL5QtIFwtJvA7DbYk9PNto", "call_id": "3f84eb74-01be-4253-bfbf-9ff262cd6e92", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rqjtpwksivmjpm", "response_id": "chatcmpl-EvGUuGct6vOIUZ9MV9IJhlGghH0cE", "call_id": "2e893634-e217-421e-bf3c-2677f161bfcd", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rqjtpwksivmjpm", "response_id": "chatcmpl-EvGUywUjT0pIlKUnTy494RGIuKFWJ", "call_id": "3677fa77-6132-4bd2-ade5-2afc1f31222e", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rqjtpwksivmjpm", "response_id": "chatcmpl-EvGUzwGv0VXiYqHFLsFeosilJC96S", "call_id": "f01b83d4-6b78-4d07-96a4-228b90cf680f", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rqssiokadvykjb", "response_id": "chatcmpl-EvGUz67N1ttXTVZ9E2ptxzAjezUhp", "call_id": "88007b74-2601-4621-94f8-96f0332d1ec6", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rqssiokadvykjb", "response_id": "chatcmpl-EvGV3FOuaI36rkjoc7YTFt0rgfWV5", "call_id": "10099b3c-aca4-475c-89bf-c77ab573ec18", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[followup_native_nolog] {"status": [200, 200], "answer": "rqhtplfaayejtl", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 400], "answer": null, "turn1_answer": "ok", "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_iTTt2dkmJUUXockBhn9OxCcmS1BsYhI6FjjtZT7d03D8VwrFjZauhG3bo7_umeiysDu5mWiSdmw-d-7T_fFG3G0EENehXJLI9OZnMm00MOSpWO6TZ6r-W_W-5w_8W9InPipEt0u6NzEo4m0ri4Kwd6U1sOAxYa-degkncvN1cU1ZMXKQtdyLVdtNjZ82OibLdjtb6YkxfC3m7rzhPAyEFE1D86pJ4HY0B", "turn1_error": null,
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqybfkopdzkryd", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.00011025 | True | False | False | 1 | False | False | True | ['True']
chat_nolog_stream | 200 | True | 1 | ['success'] | False | False | True | ['False'] | 1.0 | 8.325e-05 | True | False | False | 1 | False | False | True | ['True']
responses_nolog_stream | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 9.075e-05 | True | False | False | 1 | False | False | True | ['True']
messages_nolog_stream | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 7.875e-05 | True | False | False | 1 | False | False | True | ['True']
tool_call_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.00023625 | True | False | False | 1 | False | False | True | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.0002385 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.4e-05 | True | False | False | 1 | False | False | True | ['True']
cache_nolog_miss | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.55e-05 | True | False | False | 1 | False | False | True | ['True']
cache_nolog_hit_after_nolog | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 8.55e-05 | True | False | False | 1 | False | False | True | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.55e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 7.875e-05 | True | True | True | 1 | True | True | False | ['None']
cache_nolog_hit_after_plain | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 7.425e-05 | True | False | False | 1 | False | False | True | ['True']
followup_native_nolog | [200, 200] | True | 2 | ['success'] | False | False | True | ['None'] | 2.0 | 0.0001695 | True | False | False | 2 | False | False | True | ['True']
followup_chat_route_nolog | [200, 400] | False | 2 | ['failure', 'success'] | False | False | True | ['False', 'None'] | 1.0 | 0.0 | True | False | False | 2 | False | False | True | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUplrGYJuYkUHHndam6OMypbiHW", "spend": 0.00011025, "call_id": "cac94892-add2-4f5f-87fd-fa342080367d", "spend_request_ids": ["chatcmpl-EvGUplrGYJuYkUHHndam6OMypbiHW"]}
chat_nolog_stream {"spend": 8.325e-05, "spend_request_ids": ["chatcmpl-EvGUqlFkeZx1d3g7Eo1FGny6i5nbL"]}
responses_nolog_stream {"response_id": "resp_C5CdZDrM3QnoRjIh92r24ysCb8f7wagKYJep24FIp6rEBy64RPVRlHJzkmNIC7a9Z38mHYKUuzKn6av54v40KBL99gtHCNADrtbgEzt7EyHK4Dm70f1FJkTworUQpTeYWKg_PI9a-ZYaGxmDXcYIv4_a0Hhoicty6z8p-BwlRF-xga3azeL_JDvNGyxKCqutyxCGI2oLJzEqxe8fz96xqfw4XFCidBJ4XSMgP6D1geTvwK5acP27_pogjABWCtdr17ortE3_9ikkpAGPBFKWVsykDfwrDP7Bhp3CkVFDniX1_X8fCbJnpWeU6A0WhEoQyzirKaORgj4IPfdm1fJTHTH9n7ieZe5dEQ7w46o7fkpDEgdcBnoyUGONbX5gBlzFCFWX0c2Z_hFXsAemCT8QK9jl6zVYcir6cOjdzsoCIquUxTowJSWWmM_smQ6JA_2ECHuZIY51r4YEr_ocT8uEG2wwAG3CX7Durw_R-cTPi_MmltI-lDELbvcKzd1SExuIXaHonnxNgoh-CTiIUh1ubhLyk5YcfgY=", "spend": 9.075e-05, "spend_requ
messages_nolog_stream {"spend": 7.875e-05, "spend_request_ids": ["msg_2c15826f-38a8-4f52-84bf-9b98cc7fbe06"]}
tool_call_nolog {"sink_tool_desc": true, "spend": 0.00023625, "call_id": "c1955c99-6e4c-44e1-8320-ba777cf38536", "spend_request_ids": ["chatcmpl-EvGUsmtyd7cht3peHjdq6P7V76oqk"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.0002385, "call_id": "c8dbf6ef-8960-48ef-8d5d-601e3ad1d97d", "spend_request_ids": ["chatcmpl-EvGUtC6vqygr0MIl1GKPeXq0xHivg"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUutdqL5QtIFwtJvA7DbYk9PNto", "team_spend": 8.400000000000001e-05, "spend": 8.4e-05, "call_id": "3f84eb74-01be-4253-bfbf-9ff262cd6e92", "spend_request_ids": ["chatcmpl-EvGUutdqL5QtIFwtJvA7DbYk9PNto"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvGUuGct6vOIUZ9MV9IJhlGghH0cE", "spend": 8.55e-05, "call_id": "2e893634-e217-421e-bf3c-2677f161bfcd", "spend_request_ids": ["chatcmpl-EvGUuGct6vOIUZ9MV9IJhlGghH0cE"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUywUjT0pIlKUnTy494RGIuKFWJ", "spend": 8.55e-05, "call_id": "3677fa77-6132-4bd2-ade5-2afc1f31222e", "spend_request_ids": ["chatcmpl-EvGUywUjT0pIlKUnTy494RGIuKFWJ"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUzwGv0VXiYqHFLsFeosilJC96S", "spend": 8.55e-05, "call_id": "f01b83d4-6b78-4d07-96a4-228b90cf680f", "spend_request_ids": ["chatcmpl-EvGUzwGv0VXiYqHFLsFeosilJC96S"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvGUz67N1ttXTVZ9E2ptxzAjezUhp", "spend": 7.875e-05, "call_id": "88007b74-2601-4621-94f8-96f0332d1ec6", "spend_request_ids": ["chatcmpl-EvGUz67N1ttXTVZ9E2ptxzAjezUhp"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvGV3FOuaI36rkjoc7YTFt0rgfWV5", "spend": 7.425e-05, "call_id": "10099b3c-aca4-475c-89bf-c77ab573ec18", "spend_request_ids": ["chatcmpl-EvGV3FOuaI36rkjoc7YTFt0rgfWV5"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0001695, "spend_request_ids": ["resp_6wX0YOnlwJ0e6AONFyMnxzcq4UV_usCGUbMc0w4AFn66qA1GNRAVK-s7c03FpAPEkeDlTfsC9wkUvIAPq7MFCGCKnI-FeT3BWS7GsMN295YQC-AnVGEDMwwe_4_vyNedXjTfvFfmbQYHgXD5no8hmWdjGTSq06KMnZAwHN5KQgHb6iOj3KSb61Q6J3DWa0bhzURhRuyX3WKWWbygbOsYKirdQqinxQrlMPMW4Jmua4UaU0TnT3SD_ShnIrX-LqVEnVAMHiQSZpRviyjKoCWp63ffuavDtAhp6dMULm09MjfgktG80kbxbYUVStT2KUiR77eLE4MCDgmrUhD8H89zL-7xH7P4NFRlUQB3gCK4j8qaRrrsMky0VCtlR5Ha8-kkqtsT1tPC6p2YzNL4WWdtkAsUlEFmOnVlJdwTY0fBCzSwFsx2sWb_SgQaz9-5uulUKyaxxTVn5wpKO4kEgMGRkOyD-0nRmjazXXGUsLqRaUeqHmaOvwUDCew_UA
followup_chat_route_nolog {"turn2_recalled": false, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_iTTt2dkmJUUXockBhn9OxCcmS1BsYhI6FjjtZT7d03D8VwrFjZauhG3bo7_umeiysDu5mWiSdmw-d-7T_fFG3G0EENehXJLI9OZnMm00MOSpWO6TZ6r-W_W-5w_8W9InPipEt0u6NzEo4m0ri4Kwd6U1sOAxYa-degkncvN1cU1ZMXKQtdyLVdtNjZ82OibLdjtb6YkxfC3m7rzhPAyEFE1D86pJ4HY0B", "spend": 0.0, "spend_request_ids": ["63edd414-06dc-4deb-8f75-2e127c1d6f2b", "chatcmpl-EvGVDXlrbJGmvimKCul3johRFjb03"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvGVV2UMgb5b2rrMWhjaGgKwzQwEW", "chatcmpl-EvGVMr2rnzbeyGzbxBszr4bBQ2t9x"]}
```

#### cases2

```text
$ python -I /tmp/lit11195-qa-cases2.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/cases2.json
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-h5-redact-main-cache_seq_a-14a46f", "key": "sk-<rig virtual key>", "prompt_marker": "pm829702b126314153a693dac01884eba5", "answer_marker": "rqywoeyxvxbeom", "status": 200, "answer": "rqywoeyxvxbeom", "response_id": "chatcmpl-EvGW1emVT6kftWOG1qIBBPS9
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-h5-redact-main-cache_seq_a-14a46f", "key": "sk-<rig virtual key>", "prompt_marker": "pm829702b126314153a693dac01884eba5", "answer_marker": "rqywoeyxvxbeom", "status": 200, "answer": "rqywoeyxvxbeom", "response_id": "chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-h5-redact-main-cache_seq_a-14a46f", "key": "sk-<rig virtual key>", "prompt_marker": "pm829702b126314153a693dac01884eba5", "answer_marker": "rqywoeyxvxbeom", "status": 200, "answer": "rqywoeyxvxbeom", "response_id": "chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-h5-redact-main-cache_seq_b-878fae", "key": "sk-<rig virtual key>", "prompt_marker": "pm901be31f40954a4f8b99716430003383", "answer_marker": "rqjzkzmrrzzesk", "status": 200, "answer": "rqjzkzrrzzesk", "response_id": "chatcmpl-EvGWBgTtA5O8NNa808b3C5dio
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-h5-redact-main-cache_seq_b-878fae", "key": "sk-<rig virtual key>", "prompt_marker": "pm901be31f40954a4f8b99716430003383", "answer_marker": "rqjzkzmrrzzesk", "status": 200, "answer": "rqjzkzrrzzesk", "response_id": "chatcmpl-EvGWBgTtA5O8NNa808b3C5dioS
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-h5-redact-main-followup_chat_route_header-0ea669", "key": "sk-<rig virtual key>", "prompt_marker": "pmd11972a3fe2f4eb09f1a09e15b97bc6a", "answer_marker": "rqplvxzzltzwlt", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_2uDBsNCRyq9Tcqrwm7YQwTV93M7M1IdzcPrIiW-q-
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | True | chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l6Gxd | False | 1 | False | False | True | [None]
cache_a2_nolog_hit | 200 | True | chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l6Gxd | True | 1 | False | False | True | [True]
cache_a3_plain_hit | 200 | True | chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l6Gxd | True | 1 | True | True | False | [True]
cache_b1_plain_miss | 200 | False | chatcmpl-EvGWBgTtA5O8NNa808b3C5dioSVOC | False | 1 | True | False | False | [None]
cache_b2_nolog_hit | 200 | False | chatcmpl-EvGWBgTtA5O8NNa808b3C5dioSVOC | True | 1 | False | False | True | [True]
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-h5-redact-main-cache_seq_a-14a46f [{"request_id": "chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l6Gxd", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": true}, {"request_id": "chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l6Gxd_cache_hit1797316893.2599072", "cache_hit": "True", "prompt": false, "answer": false, "redacted": true, "no_log": true}, {"request_id": "chatcmpl-EvGW1emVT6kftWOG1qIBBPS9l6Gxd_cache_hit1797316896.287689", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": null}]
spend rows for qa2-h5-redact-main-cache_seq_b-878fae [{"request_id": "chatcmpl-EvGWBgTtA5O8NNa808b3C5dioSVOC", "cache_hit": "None", "prompt": true, "answer": false, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvGWBgTtA5O8NNa808b3C5dioSVOC_cache_hit1797316902.9807715", "cache_hit": "True", "prompt": false, "answer": false, "redacted": true, "no_log": true}]
spend rows for qa2-h5-redact-main-followup_chat_route_header-0ea669 [{"request_id": "chatcmpl-EvGWIPWfj51YGKXaufKDfnVgm2ow3", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "d47a4e4d-53cd-4f6a-8628-fb3a603807fa", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_2uDBsNCRyq9Tcqrwm7YQwTV93M7M1IdzcPrIiW-q-PHhtIGAu62aL-JgDfUdOX-TlXZF1ddOLcdP8FUbI65_2xOwrrg8lGe9lNrEoX80pcxRo0oK0J9W84kDq3Jbn
```

#### burst

```text
$ python -I /tmp/lit11195-qa-burst.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/burst.json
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
  "p50_s": 2.59,
  "max_s": 3.83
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
  "p50_s": 2.64,
  "max_s": 3.7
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
  "max_s": 1.22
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
  "p50_s": 0.98,
  "max_s": 1.22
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
  "p50_s": 0.69,
  "max_s": 0.82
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
  "p50_s": 0.77,
  "max_s": 0.93
 },
 "burst_wall_secs": 3.87,
 "outage_wall_secs": 1.23,
 "recovery_wall_secs": 0.93,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

#### burst2

```text
$ python -I /tmp/lit11195-qa-burst2.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/burst2.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 38,
  "sink_events": 38,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 70.66,
  "max_s": 120.19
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
  "p50_s": 70.7,
  "max_s": 120.16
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
  "max_s": 1.25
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
  "p50_s": 1.14,
  "max_s": 1.47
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
  "p50_s": 0.65,
  "max_s": 0.78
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
  "p50_s": 0.78,
  "max_s": 0.89
 },
 "burst_wall_secs": 120.22,
 "outage_wall_secs": 1.48,
 "recovery_wall_secs": 0.9,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

#### burst3

```text
$ python -I /tmp/lit11195-qa-burst3.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/burst3.json
{
 "burst/nolog": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 35,
  "sink_events": 35,
  "sink_prompt": 0,
  "spend_prompt": 0,
  "p50_s": 12.5,
  "max_s": 120.23
 },
 "burst/plain": {
  "n": 50,
  "statuses": [
   "200",
   "APITimeoutError"
  ],
  "client_ok": 35,
  "sink_events": 35,
  "sink_prompt": 35,
  "spend_prompt": 50,
  "p50_s": 37.95,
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
  "p50_s": 1.01,
  "max_s": 1.14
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
  "p50_s": 0.99,
  "max_s": 1.6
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
  "p50_s": 0.63,
  "max_s": 0.82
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
  "p50_s": 0.63,
  "max_s": 0.73
 },
 "burst_wall_secs": 120.23,
 "outage_wall_secs": 1.61,
 "recovery_wall_secs": 0.82,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

#### burst4

```text
$ python -I /tmp/lit11195-qa-burst4.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/burst4.json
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
  "p50_s": 2.99,
  "max_s": 3.55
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
  "max_s": 3.32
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
  "p50_s": 0.87,
  "max_s": 1.14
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
  "p50_s": 0.87,
  "max_s": 1.13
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
  "p50_s": 0.85,
  "max_s": 0.95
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
  "p50_s": 0.77,
  "max_s": 0.8
 },
 "burst_wall_secs": 3.58,
 "outage_wall_secs": 1.14,
 "recovery_wall_secs": 0.95,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

#### burst5

```text
$ python -I /tmp/lit11195-qa-burst5.py 21623 h5-redact-main /tmp/lit11195-qa-h5-redact-main/burst5.json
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
  "max_s": 21.59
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
  "p50_s": 2.51,
  "max_s": 3.81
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
  "p50_s": 0.89,
  "max_s": 1.06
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
  "p50_s": 1.05,
  "max_s": 1.24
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
  "p50_s": 0.8,
  "max_s": 0.95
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
  "p50_s": 0.71,
  "max_s": 0.88
 },
 "burst_wall_secs": 21.63,
 "outage_wall_secs": 1.25,
 "recovery_wall_secs": 0.95,
 "spend_rows_burst_key": 100,
 "spend_rows_outage_key": 30,
 "prom_requests_burst_key": 100.0,
 "prom_requests_outage_key": 30.0,
 "proxy_alive": true
}
```

## `no_log_mode: redact` and `log_raw_request_response: true`, OTel default logger, admin custom callback

### Before, merge base 02108437a48 (b5-redact-raw)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21613}
  no_log_mode: redact
  log_raw_request_response: true
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cb_cases

```text
$ python -I /tmp/lit11195-qa-cb_cases.py 21612 b5-redact-raw /tmp/lit11195-qa-b5-redact-raw/cb_cases.json
[chat_nolog] {"case": "chat_nolog", "call_id": "9bbfe486-4cf6-4c49-b788-e786d32cb0f4", "p": "pmde5cedd514794411b287128b381e963b", "u": "rqsztzafdhvraw", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "58c0938f-df42-4d60-a2d6-0f7cc0cde0c4", "p": "pm3095a1a804594caab971d3e2b77b11f7", "u": "rqxnofzcehgsib", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "a358444b-13fd-4316-875f-afde0e835581", "p": "pm632e192927f1474eb187a15b5ee93475", "u": "rqzriwhsgpzysd", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "9637f708-f89e-4a0c-84a1-9440d981b6e9", "p": "pm26c101870e174930b985c6009fdc3262", "u": "rqrljtxaxjrezf", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "a55f6810-2ab4-4b48-b941-39da806f0e02", "p": "pm6c993854c5254221ba374bc13b1a9939", "u": "rqkymdxceizpvr", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "485f9bfb-48a0-4060-a2a2-6303d3d0b3c6", "p": "pm336508c4f52e41d5b03bb1ee4105ddd6", "u": "rqsisbbvbfvnqr", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "6d23ad97-c8a6-4c70-a5c1-5a27014e3e9e", "p": "pm82528a41a19049bb98f3808db6531c90", "u": "rqczwyzfgxmghf", "status": 200, "answer_ok": false}
[tool_call_nolog_stream] {"case": "tool_call_nolog_stream", "call_id": "03dc89ef-109f-4ec3-b487-bab24785b145", "p": "pm1b807685c49445799c3fdc45e69fb1ea", "u": "rqedyshdbrsgij", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "e312e00a-df28-45a7-a81f-f45bc1b6fb57", "p": "pmcf0af31f4902432ebc54137cef2642be", "u": "rqasskitscabhc", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "e9b8d46d-f32f-4be0-bffd-d58b43baa42c", "p": "pm8c3742a25a4743b8b7642e735e4ffd19", "u": "rqojmgmflvywlz", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "1dc76d4f-7d0b-4efe-8e8e-6d831f34ce92", "p": "pm953045a161de4908afc8f9523a3363c4", "u": "rqjbkgmjwvslqy", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "8be1c7c3-0582-4549-8d75-a18459e15687", "p": "pm6804bec9abf843c2bad1b1b7a2dc0ca6", "u": "rqitfyaxlcvkrf", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "50a20920-beda-42cb-9059-86f79dd985a1", "p": "pmb82c374f0590470d8549b9e3ff35433b", "u": "rqaxqextivsrfz", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "5e488d60-7f57-4481-b6dd-a4ccdc56aa92", "p": "pm5e3b12999844426abf91c13b6d6b7b5c", "u": "rqsrdssktsnzqh", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "b2b2efdf-3ea8-4101-9e5f-cd40be5cc6b6", "p": "pma6a0c32ee12e404c82b5358791640261", "u": "rqygiuwmsdybpz", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "38db12d6-8c87-4e4c-b2da-20a50173690a", "p": "pmc9b64559cf8340569aeb76923da4a145", "u": "rqotijzkjvidka", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "838a554e-4cc1-43d9-9a3d-4b26c7c5050b", "p": "pmbde069fb71454146b000df8efa2d59be", "u": "rqyshsjtelxcho", "status": 200, "answer_ok": true}
[responses_plain_stream] {"case": "responses_plain_stream", "call_id": "f69fbc29-4a8a-4f36-9e60-ff203edf8a6a", "p": "pm97a95d8d8adb41d6904ba6487a5d6fa4", "u": "rqhaizbqjgfmdy", "status": 200, "answer_ok": false}
[messages_plain_stream] {"case": "messages_plain_stream", "call_id": "6ece3c10-6be1-492f-ac15-74127f7abce1", "p": "pm74d41918806640ff84874a533c5e3bf6", "u": "rqwzozzgnavetm", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | provider_request | raw_request_copy | metadata_raw_request | served_output_texts | original_response | tokens | cost
chat_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog | 200 | False | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_provider_400 | 400 | None | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | ['original_response'] | ['2 keys, all kept'] | ['2 keys, all kept'] | ['redacted-by-litellm'] | [None] | ['<str, 692 chars>'] | [60] | [8.625000000000001e-05]
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | ['served_output_texts'] | ['4 keys, all kept'] | ['4 keys, all kept'] | ['redacted-by-litellm'] | ['tuple'] | ['<coroutine, 71 chars>'] | [57] | [8.025e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | ['raw_request_typed_dict'] | ['original_response'] | ['0 keys, all kept'] | ['4 keys, all kept'] | ['redacted-by-litellm'] | [None] | ['<str, 2574 chars>'] | [60] | [8.999999999999999e-05]
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | ['served_output_texts'] | ['5 keys, all kept'] | ['5 keys, all kept'] | ['redacted-by-litellm'] | ['tuple'] | [None] | [59] | [8.925e-05]
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | [] | ['3 keys, all kept'] | ['3 keys, all kept'] | ['redacted-by-litellm'] | [None] | [None] | [63] | [9.224999999999999e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['2 keys, all kept'] | ['2 keys, all kept'] | ['<str, 309 chars>'] | ['tuple'] | ['<str, 692 chars>'] | [57] | [8.400000000000001e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['4 keys, all kept'] | ['4 keys, all kept'] | ['<str, 334 chars>'] | ['tuple'] | ['<coroutine, 75 chars>'] | [55] | [7.875e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['0 keys, all kept'] | ['2 keys, all kept'] | ['<str, 320 chars>'] | ['tuple'] | ['<str, 2575 chars>'] | [55] | [8.625e-05]
responses_plain_stream | 200 | False | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | [] | ['3 keys, all kept'] | ['3 keys, all kept'] | ['<str, 336 chars>'] | [None] | [None] | [61] | [9.075e-05]
messages_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['5 keys, all kept'] | ['5 keys, all kept'] | ['<str, 490 chars>'] | ['tuple'] | [None] | [57] | [8.774999999999999e-05]
```

#### stream_reps

```text
$ python -I /tmp/lit11195-qa-stream_reps.py 21612 b5-redact-raw /tmp/lit11195-qa-b5-redact-raw/stream_reps.json
case | requests | 200s | answer exactly as asked | callback events | served_output_texts present | served_output_texts holds the answer | requests with the prompt in any field | requests with the answer in any other field
chat_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
messages_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
responses_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
chat_header_redaction_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0
messages_header_redaction_stream | 4 | 4 | 4 | 4 | 3 | 3 | 4 | 0
chat_plain_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4
messages_plain_stream | 4 | 4 | 4 | 4 | 3 | 3 | 4 | 4
```

#### post_raw

```text
$ python -I /tmp/lit11195-qa-post_raw.py <port> b5-redact-raw /tmp/lit11195-qa-b5-redact-raw/post_raw.json
case | requests | sink_events | sink_prompt | sink_answer | spend_rows | spend_prompt | spend_answer | trace | trace_prompt | trace_answer | spend metadata.raw_request
chat_nolog | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | ['None']
chat_nolog_stream | 5 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 0 | 0 | ['None']
responses_nolog | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | ['None']
responses_nolog_stream | 5 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 0 | 0 | ['None']
messages_nolog | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | ['None']
messages_nolog_stream | 5 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 0 | 0 | ['None']
tool_call_nolog | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | ['None']
tool_call_nolog_stream | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | ['None']
chat_nolog_provider_400 | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | ['None']
chat_header_redaction | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 1 | ['None']
chat_header_redaction_stream | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 5 | 0 | ['None']
messages_header_redaction | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 1 | ['None']
messages_header_redaction_stream | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 5 | 0 | ['None']
responses_header_redaction_stream | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 0 | ['None']
chat_plain | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | ['None']
chat_plain_stream | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | ['None']
responses_plain | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | ['None']
responses_plain_stream | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | ['None']
messages_plain_stream | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | ['None']
```

### After, 0e12dd14f02 (h5-redact-raw)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21633}
  no_log_mode: redact
  log_raw_request_response: true
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cb_cases

```text
$ python -I /tmp/lit11195-qa-cb_cases.py 21632 h5-redact-raw /tmp/lit11195-qa-h5-redact-raw/cb_cases.json
[chat_nolog] {"case": "chat_nolog", "call_id": "9066089e-609a-4dae-a05e-d17768006ded", "p": "pm1a2a01fbaace49499febb8b58a9fe490", "u": "rqakmqyxohzzbg", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "27fd7b3a-79a6-4800-a3d1-e7cf574a0299", "p": "pm35ff8cf6ab844da1a731c752184fccf7", "u": "rqipkbtqfuyjgl", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "76a7ad6a-f1eb-45d8-9f83-6882d248c763", "p": "pm91c53e6eb5414629a0e7ad247302aea1", "u": "rqjlujhuohvzdp", "status": 200, "answer_ok": false}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "026a8153-3f00-4f87-bb6f-8f2a6d921377", "p": "pm8f6eecaea7354a1eb6a47755ffe7d189", "u": "rqntffkeguxsvu", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "a2983404-85a9-4be4-98e4-a9264241bc17", "p": "pmc2e05d6485b9458caff91f060d8e1775", "u": "rqchdjmnehpqgo", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "04eee154-d8b5-4359-aee9-9480013471ea", "p": "pm898d631a57ea4879902f40d99dde6309", "u": "rqbamuybkeufpp", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "dc91b99b-4494-4e96-ab7a-e925ec7e30f9", "p": "pm754a0821932e4d15b083b829f476081b", "u": "rqefnvhjvczmjg", "status": 200, "answer_ok": true}
[tool_call_nolog_stream] {"case": "tool_call_nolog_stream", "call_id": "74f0ee3c-59e1-458c-aa68-239a21ddbcf9", "p": "pm41d63cd91d194a9ea37f7e1a32559885", "u": "rqfzoyfkswifcs", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "7ab5d130-6bd2-42cc-96c6-525dd42fbb92", "p": "pm9ba94866c3274deb8ae26a9ae873fd29", "u": "rqfgvoqloxlozt", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "d5c938ea-d6ed-4f52-94b1-666b1b3c7adb", "p": "pmfe6e0d9b5fc448d69c0bdc2f429c613b", "u": "rqbyujzpkrqiab", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "a3bdbe72-a789-4c32-ba2a-4e7926d55afe", "p": "pm009bb85f8f4c4ee8b97196b275a3e3ab", "u": "rqvtwwgjsgevem", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "9076d207-d8be-4b0e-9b06-e21f2b093e2d", "p": "pm5dd46029bbe541fc853f41e11c377348", "u": "rqyluonbiutqgy", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "8d3eb0f8-1548-4d8c-9ca0-5c633c77a30b", "p": "pm8b88f729315548c28858c4c68871c434", "u": "rqjfciyrrpnkhx", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "9abc35f2-8ed7-497d-bb45-be57a818d1a5", "p": "pmb258406887fb448ea96717df2a25ba29", "u": "rqtquiqelvemmk", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "645cbc96-e53e-421b-b643-cec80f41899e", "p": "pmf446df05ab59444ba449c90180f717dc", "u": "rqxyfugisrfgtw", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "63121048-2de8-4cd5-9ef8-bca324db5e42", "p": "pmc1a9bd0e1c734862992128750c34771d", "u": "rqntsozcvsgjib", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "2f60c821-30b8-43ae-842c-2eaf7ffcecb7", "p": "pmcd1db7d92f284234af1405b26df9561c", "u": "rqejoirtjphnks", "status": 200, "answer_ok": true}
[responses_plain_stream] {"case": "responses_plain_stream", "call_id": "036acba8-3149-41ee-a03f-e8251cfacf58", "p": "pm874af7d9aa954753acd5cf721f8e2b6c", "u": "rqwngzujwwihbr", "status": 200, "answer_ok": true}
[messages_plain_stream] {"case": "messages_plain_stream", "call_id": "42c49a14-8724-4af4-ace3-24ba0c781954", "p": "pmef060b72c6154adb91e12c03c9e144f0", "u": "rqpidzouukclul", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | provider_request | raw_request_copy | metadata_raw_request | served_output_texts | original_response | tokens | cost
chat_nolog | 200 | True | 1 | ['success'] | [] | [] | ["2 keys, kept ['model']"] | ["2 keys, kept ['model']"] | ['redacted-by-litellm'] | [None] | ['redacted-by-litellm'] | [56] | [7.950000000000001e-05]
chat_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["4 keys, kept ['model']"] | ["4 keys, kept ['model']"] | ['redacted-by-litellm'] | [None] | ['redacted-by-litellm'] | [58] | [8.85e-05]
responses_nolog | 200 | False | 1 | ['success'] | [] | [] | ['0 keys, all kept'] | ["2 keys, kept ['model']"] | ['redacted-by-litellm'] | [None] | ['redacted-by-litellm'] | [59] | [8.925e-05]
responses_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["3 keys, kept ['model']"] | ["3 keys, kept ['model']"] | ['redacted-by-litellm'] | [None] | [None] | [59] | [8.925e-05]
messages_nolog | 200 | True | 1 | ['success'] | [] | [] | ['0 keys, all kept'] | ["4 keys, kept ['model']"] | ['redacted-by-litellm'] | [None] | ['redacted-by-litellm'] | [59] | [8.55e-05]
messages_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["5 keys, kept ['model']"] | ["5 keys, kept ['model']"] | ['redacted-by-litellm'] | [None] | [None] | [55] | [8.625e-05]
tool_call_nolog | 200 | True | 1 | ['success'] | [] | [] | ["4 keys, kept ['model', 'tool_choice', 'tools']"] | ["4 keys, kept ['model', 'tool_choice', 'tools']"] | ['redacted-by-litellm'] | [None] | ['redacted-by-litellm'] | [185] | [0.00022875]
tool_call_nolog_stream | 200 | True | 1 | ['success'] | [] | [] | ["6 keys, kept ['model', 'tool_choice', 'tools']"] | ["6 keys, kept ['model', 'tool_choice', 'tools']"] | ['redacted-by-litellm'] | [None] | ['redacted-by-litellm'] | [187] | [0.00023024999999999999]
chat_nolog_provider_400 | 400 | None | 1 | ['failure'] | [] | [] | ["3 keys, kept ['model']"] | ["3 keys, kept ['model']"] | ['redacted-by-litellm'] | [None] | [None] | [0] | [0.0]
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | ['original_response'] | ['2 keys, all kept'] | ['2 keys, all kept'] | ['redacted-by-litellm'] | [None] | ['<str, 692 chars>'] | [61] | [8.7e-05]
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | ['served_output_texts'] | ['4 keys, all kept'] | ['4 keys, all kept'] | ['redacted-by-litellm'] | ['tuple'] | ['<coroutine, 75 chars>'] | [59] | [8.175000000000001e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | ['raw_request_typed_dict'] | ['original_response'] | ['0 keys, all kept'] | ['4 keys, all kept'] | ['redacted-by-litellm'] | [None] | ['<str, 2574 chars>'] | [55] | [8.625e-05]
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | ['served_output_texts'] | ['5 keys, all kept'] | ['5 keys, all kept'] | ['redacted-by-litellm'] | ['tuple'] | [None] | [58] | [8.85e-05]
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args', 'raw_request_typed_dict'] | [] | ['3 keys, all kept'] | ['3 keys, all kept'] | ['redacted-by-litellm'] | [None] | [None] | [53] | [8.1e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['2 keys, all kept'] | ['2 keys, all kept'] | ['<str, 309 chars>'] | ['tuple'] | ['<str, 692 chars>'] | [53] | [8.1e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['4 keys, all kept'] | ['4 keys, all kept'] | ['<str, 334 chars>'] | ['tuple'] | ['<coroutine, 71 chars>'] | [57] | [8.400000000000001e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['0 keys, all kept'] | ['2 keys, all kept'] | ['<str, 320 chars>'] | ['tuple'] | ['<str, 2575 chars>'] | [57] | [8.774999999999999e-05]
responses_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'standard_logging_object'] | ['3 keys, all kept'] | ['3 keys, all kept'] | ['<str, 336 chars>'] | [None] | [None] | [58] | [8.475e-05]
messages_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'raw_request_typed_dict', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['5 keys, all kept'] | ['5 keys, all kept'] | ['<str, 490 chars>'] | ['tuple'] | [None] | [57] | [8.025e-05]
```

#### stream_reps

```text
$ python -I /tmp/lit11195-qa-stream_reps.py 21632 h5-redact-raw /tmp/lit11195-qa-h5-redact-raw/stream_reps.json
case | requests | 200s | answer exactly as asked | callback events | served_output_texts present | served_output_texts holds the answer | requests with the prompt in any field | requests with the answer in any other field
chat_nolog_stream | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0
messages_nolog_stream | 4 | 4 | 3 | 4 | 0 | 0 | 0 | 0
responses_nolog_stream | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0
chat_header_redaction_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0
messages_header_redaction_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0
chat_plain_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4
messages_plain_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4
```

#### post_raw

```text
$ python -I /tmp/lit11195-qa-post_raw.py <port> h5-redact-raw /tmp/lit11195-qa-h5-redact-raw/post_raw.json
case | requests | sink_events | sink_prompt | sink_answer | spend_rows | spend_prompt | spend_answer | trace | trace_prompt | trace_answer | spend metadata.raw_request
chat_nolog | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ['None']
chat_nolog_stream | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 0 | 0 | ['None']
responses_nolog | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ['None']
responses_nolog_stream | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 0 | 0 | ['None']
messages_nolog | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ['None']
messages_nolog_stream | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 0 | 0 | ['None']
tool_call_nolog | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ['None']
tool_call_nolog_stream | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ['None']
chat_nolog_provider_400 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ['None']
chat_header_redaction | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 1 | ['None']
chat_header_redaction_stream | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 5 | 0 | ['None']
messages_header_redaction | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 1 | ['None']
messages_header_redaction_stream | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 5 | 0 | ['None']
responses_header_redaction_stream | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 0 | ['None']
chat_plain | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | ['None']
chat_plain_stream | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | ['None']
responses_plain | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | ['None']
responses_plain_stream | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | ['None']
messages_plain_stream | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | ['None']
```

## `no_log_mode` unset, OTel default logger, admin custom callback

### Before, merge base 02108437a48 (b5-unset-main)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21601}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cases

```text
$ python -I /tmp/lit11195-qa-cases.py 21600 b5-unset-main /tmp/lit11195-qa-b5-unset-main/cases.json
[chat_nolog] {"status": 200, "answer": "rqxvnsobubetmn", "response_id": "chatcmpl-EvGUFX5zJqmWfUw88NFG6U5CYrg0F", "call_id": "ea339212-c820-44a7-99cf-033aaf9717c6", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[chat_nolog_stream] {"status": 200, "answer": "rqivsowdmpmymt"}
[responses_nolog_stream] {"status": 200, "answer": "rqhhurceyoqhpk", "response_id": "resp_-mN5Lty-zRMvZoTZaALe7XAELBlx8xfBbkiKHnBtQjVloT3kPZcYF43h7eRY9u3-JvuKp_6gNS5ViXV_Vld-URFVJx4klTIsVRYf3d2M4r3rkTkVDOYsHOh7-53XbvgvDhWwuL5dmtVa9H8U1zcO-UiFOkN1hcwUEx2oZWfAgin0vuOmRmk7oLksK5QV0PYJSOcQez7ZaumPgPJZmzULSkXxmbjP_8eQbTj14orE5dX7vbKlWfnmHpNaWKjffQPn1DcewB_esSAOYtshvhHJj80wMLqCWuUTXuwZcCqEY_Cd6L7b-hye4zKwIri9Wa9mk6zARlc_NAhstbH
[messages_nolog_stream] {"status": 200, "answer": "rqftryyuvvsbwo", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 44, "output_tokens": 12, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqqjdqlmnbfwtt\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqqjdqlmnbfwtt\\\"}\"]", "call_id": "4cee9da7-62e1-4d00-a022-081ec68cb4c7", "tool_desc_marker": "td4cc736de641942938fea5bc225f60dd2"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqfgrnnjigzkxz\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqfgrnnjigzkxz\\\"}\"]", "call_id": "b4092947-a4fd-4e2b-bff6-b2faeacf14aa", "tool_desc_marker": "td4cc736de641942938fea5bc225f60dd2"}
[team_key_nolog] {"status": 200, "answer": "rqkbtfzoxbldcy", "response_id": "chatcmpl-EvGULz8g0gWhgVIsNwyviXB116Ob2", "call_id": "a273bc70-b8d3-4c45-94a5-1112f5387c27", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rqbakxsjzdkahk", "response_id": "chatcmpl-EvGUMU0YHInvSxTkCW31XeaYqAwRr", "call_id": "245db6d3-1c93-4203-9ed2-fe6b1def962f", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rqbakxsjzdkahk", "response_id": "chatcmpl-EvGUP4sZvJ7MNfEQzIERJ7fL6C63f", "call_id": "19cff7fd-88ba-42eb-b287-1da9d21444e2", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rqbakxsjzdkahk", "response_id": "chatcmpl-EvGUQA0V7HSmUF1fiNaIsWUC1BkG8", "call_id": "2401440c-8b14-4a29-b24d-095b1442ca0e", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rqwdousfmzvbgh", "response_id": "chatcmpl-EvGUQNy6nlWUGmKpWPYYdmxvjZ7Pi", "call_id": "cb8548db-4434-45d8-92dd-3be0d712db7f", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rqwdousfmzv bgh", "response_id": "chatcmpl-EvGUU6wkCfL1xPJ0ncUVLTQkMU1Md", "call_id": "d6541ed5-7385-4d09-bf16-5d029d6640bf", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mo
[followup_native_nolog] {"status": [200, 200], "answer": "rqjvtalnltpnju", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 200], "answer": "rqfuuxxlokhpch", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqxoaurrriwiat", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
chat_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
responses_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
messages_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.000243 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_miss | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_hit_after_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.7e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 8.25e-05 | True | True | True | 1 | True | True | False | ['None']
cache_nolog_hit_after_plain | 200 | False | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | False | False | ['True']
followup_native_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUFX5zJqmWfUw88NFG6U5CYrg0F", "spend": 8.475e-05, "call_id": "ea339212-c820-44a7-99cf-033aaf9717c6", "spend_request_ids": ["chatcmpl-EvGUFX5zJqmWfUw88NFG6U5CYrg0F"]}
chat_nolog_stream {"spend": 8.7e-05, "spend_request_ids": ["chatcmpl-EvGUG6gupXQ4VlANnRcOR2Eimo1Wu"]}
responses_nolog_stream {"response_id": "resp_-mN5Lty-zRMvZoTZaALe7XAELBlx8xfBbkiKHnBtQjVloT3kPZcYF43h7eRY9u3-JvuKp_6gNS5ViXV_Vld-URFVJx4klTIsVRYf3d2M4r3rkTkVDOYsHOh7-53XbvgvDhWwuL5dmtVa9H8U1zcO-UiFOkN1hcwUEx2oZWfAgin0vuOmRmk7oLksK5QV0PYJSOcQez7ZaumPgPJZmzULSkXxmbjP_8eQbTj14orE5dX7vbKlWfnmHpNaWKjffQPn1DcewB_esSAOYtshvhHJj80wMLqCWuUTXuwZcCqEY_Cd6L7b-hye4zKwIri9Wa9mk6zARlc_NAhstbHPIzl8pTqE1MQ66FvrCm2PRR929TeBfXjPsSM_C1cqSM_EQO-ESw_gkZLFem4wT-SA_BjGItbSU-NEQWpS-bEbnOr7dJM5oLoHDGWcvs7XcRsTOQJu6eQ4iZMXw99ChLI8-P_I04ILoGdTKGHnGFN26VBXW7YwtUQE_yntMFYo2lcOnQug_w0NRl4EB7p1K4M9qfC52240JocC4sk=", "spend": 8.4e-05, "spend_reques
messages_nolog_stream {"spend": 8.7e-05, "spend_request_ids": ["msg_4a0985b6-3114-4fdd-9f2a-37b3170c1a8b"]}
tool_call_nolog {"sink_tool_desc": false, "spend": 0.0002445, "call_id": "4cee9da7-62e1-4d00-a022-081ec68cb4c7", "spend_request_ids": ["chatcmpl-EvGUJmzKxOhoJN681ZsIZDtiP8VI3"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.000243, "call_id": "b4092947-a4fd-4e2b-bff6-b2faeacf14aa", "spend_request_ids": ["chatcmpl-EvGUKiRSkY80kR7eTLparDYm22u0D"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvGULz8g0gWhgVIsNwyviXB116Ob2", "team_spend": 8.400000000000001e-05, "spend": 8.4e-05, "call_id": "a273bc70-b8d3-4c45-94a5-1112f5387c27", "spend_request_ids": ["chatcmpl-EvGULz8g0gWhgVIsNwyviXB116Ob2"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvGUMU0YHInvSxTkCW31XeaYqAwRr", "spend": 8.25e-05, "call_id": "245db6d3-1c93-4203-9ed2-fe6b1def962f", "spend_request_ids": ["chatcmpl-EvGUMU0YHInvSxTkCW31XeaYqAwRr"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUP4sZvJ7MNfEQzIERJ7fL6C63f", "spend": 8.25e-05, "call_id": "19cff7fd-88ba-42eb-b287-1da9d21444e2", "spend_request_ids": ["chatcmpl-EvGUP4sZvJ7MNfEQzIERJ7fL6C63f"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUQA0V7HSmUF1fiNaIsWUC1BkG8", "spend": 8.7e-05, "call_id": "2401440c-8b14-4a29-b24d-095b1442ca0e", "spend_request_ids": ["chatcmpl-EvGUQA0V7HSmUF1fiNaIsWUC1BkG8"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvGUQNy6nlWUGmKpWPYYdmxvjZ7Pi", "spend": 8.25e-05, "call_id": "cb8548db-4434-45d8-92dd-3be0d712db7f", "spend_request_ids": ["chatcmpl-EvGUQNy6nlWUGmKpWPYYdmxvjZ7Pi"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvGUU6wkCfL1xPJ0ncUVLTQkMU1Md", "spend": 8.25e-05, "call_id": "d6541ed5-7385-4d09-bf16-5d029d6640bf", "spend_request_ids": ["chatcmpl-EvGUU6wkCfL1xPJ0ncUVLTQkMU1Md"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0001965, "spend_request_ids": ["resp_xEDMm1gY6USV-93o6YoF3m-XzbuXB9JP3DTdrAzRFEkTviEQaop7uSdJK7_hvJTiUtBwNcxA355-8hTWcimYieZr_7wzy39HXm6vIWUz5bLVOZCts6w1g3Nw1_5U6ygXYDR5eJI-rBvSiuLrR04nTuKRK-F6mvmzExhLM6W1giAbYrEjtdEqtA8_6ug8WwExzs1qoAt92QJX-QdqqygT6JS-7jLa5XQJi5YjDBODfGQvP4Ef4ikp_2LSQrNi-1faE6erB1epAXg5rsW3XYSt02XljwZesDZ9lunB6bRXgRrQ7t5hWrZ_uj_UQbFgcxWS44Hy918qyLXSWM9hd33gXjPiddJ9Y9rXbB71FBu3nVICXr4O2F4K22l7Gs9idNyMb4CNTcbd4NhB584xq_7c1IKPFUlrd5O9sOgb96IfmhYmnBpl71UAbMcg3EqaFjiXJdgE1nQnLkpVC6p1vlmRw1fVd_AXj3iw40udjRip-VmLkDqaygMWQHT_Qd
followup_chat_route_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvGUo4ibAN8Cb1hG9mqzVSMRRj85a", "chatcmpl-EvGUfwmduMF90DZDmPqDCvLTcAtJV"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvGUxr7viRcpGc6njinnNg4y7PCV6", "chatcmpl-EvGUpQPLM5EJKGfZPVcHoXHqqEa1B"]}
```

#### cases2

```text
$ python -I /tmp/lit11195-qa-cases2.py 21600 b5-unset-main /tmp/lit11195-qa-b5-unset-main/cases2.json
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-b5-unset-main-cache_seq_a-705986", "key": "sk-<rig virtual key>", "prompt_marker": "pm01b2ed5b9ae742e48e17a7c7532c648a", "answer_marker": "rqhyjwujqzcjou", "status": 200, "answer": "rqhyjwujqzcjou", "response_id": "chatcmpl-EvGVUYFbTx0IADERmadHVHPcq
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-b5-unset-main-cache_seq_a-705986", "key": "sk-<rig virtual key>", "prompt_marker": "pm01b2ed5b9ae742e48e17a7c7532c648a", "answer_marker": "rqhyjwujqzcjou", "status": 200, "answer": "rqhyjwujqzcjou", "response_id": "chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-b5-unset-main-cache_seq_a-705986", "key": "sk-<rig virtual key>", "prompt_marker": "pm01b2ed5b9ae742e48e17a7c7532c648a", "answer_marker": "rqhyjwujqzcjou", "status": 200, "answer": "rqhyjwujqzcjou", "response_id": "chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-b5-unset-main-cache_seq_b-5cda09", "key": "sk-<rig virtual key>", "prompt_marker": "pmaace16365d554250b5fa4cdcb2e11431", "answer_marker": "rqmlgobtzjmauz", "status": 200, "answer": "rqmlgobtzjmauz", "response_id": "chatcmpl-EvGVexuDM2o0euqgSV1eMyS1u
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-b5-unset-main-cache_seq_b-5cda09", "key": "sk-<rig virtual key>", "prompt_marker": "pmaace16365d554250b5fa4cdcb2e11431", "answer_marker": "rqmlgobtzjmauz", "status": 200, "answer": "rqmlgobtzjmauz", "response_id": "chatcmpl-EvGVexuDM2o0euqgSV1eMyS1ui
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-b5-unset-main-followup_chat_route_header-d82403", "key": "sk-<rig virtual key>", "prompt_marker": "pmfee97ce025be4e53b2d25f0e846b4a1e", "answer_marker": "rqbzknzgawtkvm", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_2oXfftPEkI5InZUxP5qt__8NimQTTVQ6y381BgmJsD
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | True | chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1un9 | False | 0 | False | False | False | []
cache_a2_nolog_hit | 200 | True | chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1un9 | True | 0 | False | False | False | []
cache_a3_plain_hit | 200 | True | chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1un9 | True | 1 | True | True | False | [True]
cache_b1_plain_miss | 200 | True | chatcmpl-EvGVexuDM2o0euqgSV1eMyS1uiy95 | False | 1 | True | True | False | [None]
cache_b2_nolog_hit | 200 | True | chatcmpl-EvGVexuDM2o0euqgSV1eMyS1uiy95 | True | 0 | False | False | False | []
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-b5-unset-main-cache_seq_a-705986 [{"request_id": "chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1un9", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1un9_cache_hit1797316859.6068873", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvGVUYFbTx0IADERmadHVHPcq1un9_cache_hit1797316862.6431518", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": null}]
spend rows for qa2-b5-unset-main-cache_seq_b-5cda09 [{"request_id": "chatcmpl-EvGVexuDM2o0euqgSV1eMyS1uiy95", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvGVexuDM2o0euqgSV1eMyS1uiy95_cache_hit1797316869.4227934", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}]
spend rows for qa2-b5-unset-main-followup_chat_route_header-d82403 [{"request_id": "chatcmpl-EvGVkGqv743zLvKT2jXGyEDJRg39g", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "d17de991-d95f-4961-ba1b-ef7ee25c8080", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_2oXfftPEkI5InZUxP5qt__8NimQTTVQ6y381BgmJsDBDVskCXb2jSYCfaJI7hDNiDyM9HGp3albJ63MhZq_IIjSb1l5o5x37HgB-wjZrDN4hrZN3Chk6T7r-NvIEV
```

#### cb_cases

```text
$ python -I /tmp/lit11195-qa-cb_cases.py 21600 b5-unset-main /tmp/lit11195-qa-b5-unset-main/cb_cases.json
[chat_nolog] {"case": "chat_nolog", "call_id": "9982223f-21f7-48bb-9704-0c14173f5aea", "p": "pmaed4028fe1c74d04903d04b82ba0e621", "u": "rqwfavlsejekyy", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "7a77fcc9-927c-42df-b35d-27c9e96fa933", "p": "pmbd9b249200784f43936a300fe6902122", "u": "rqnmmdyytxobnd", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "b8603f97-814a-4761-bdf6-1431f95b8e3a", "p": "pmccfa1907d81740789a647852d0a8f13a", "u": "rqqamgrtbltspx", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "2dd6dbd1-0279-4b05-ad13-f59ff2afb591", "p": "pm829571fb8aa345478aa4f99a95ea59b1", "u": "rqmbekukncrewy", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "cde2be02-cbe1-4a05-aa15-540072201744", "p": "pm6143061bcccb4978802863c1022b797a", "u": "rqjnydvcmlfvjv", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "ee35a481-8c11-43bd-a18a-13b6894b2a1a", "p": "pm2cf011760f354575866c16d3ab54cfa9", "u": "rqlmagnuzfzmcj", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "96f152f1-ec58-41aa-a35b-9e9915f26204", "p": "pm2dbf163547dc4232897f8f076a95d04c", "u": "rqdaoufnhssxdp", "status": 200, "answer_ok": true}
[tool_call_nolog_stream] {"case": "tool_call_nolog_stream", "call_id": "1bea7ecb-594d-4f64-9a3b-4b707918aabc", "p": "pmc0641dff8a9d4f34a5d4c44daa3b03ab", "u": "rqfzcpomznpupt", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "04cf6aad-6ac4-435f-a977-65d96cf3e29f", "p": "pmc681debe71d84bf8a8cb597811bafce1", "u": "rqdyqvjgdvtrmh", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "9c194c49-05d5-41fc-88e7-8e8f4b651aee", "p": "pm888eab913bd545e5adf1930dec449d4f", "u": "rqmvrvmanyowfo", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "4f40d28f-44f2-4f14-969e-4dfe6e531889", "p": "pmf93f68a2911046209f7372bf4b9d42df", "u": "rqrznlnishtwir", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "c47b3a09-da41-420c-90bc-5e9c43a60315", "p": "pm10ddc3d6e8ee4382ae6c5eb91eaf08bc", "u": "rqmqywtxdesczy", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "e4eaf6de-4012-48e1-86b1-3cddf78fb6f5", "p": "pm78a1b5e8d1be44288fb0624e5ca29976", "u": "rqoqnbzzptjwpl", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "6f13a993-8eeb-44ed-984b-6107458a95b4", "p": "pm48f572dc925f46e3b310f2f257b70be0", "u": "rqhkpjuasxgnsu", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "fe0952e1-6418-4720-a21f-3197678f68dc", "p": "pm00ca4fba2f714ce180894b6bead2ddb9", "u": "rqstdvtqqnresa", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "f42b2e3b-321f-4b96-a02c-2bc91255b41f", "p": "pm233bcf0ff1bf4f34b0315355b9d2fee1", "u": "rqzdxbiejawngu", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "ea9e6730-3730-49a7-9162-30db3d2e9250", "p": "pma3598340c8764a0bbdc92a65f3f1be57", "u": "rqhjglbjxvlycz", "status": 200, "answer_ok": true}
[responses_plain_stream] {"case": "responses_plain_stream", "call_id": "fbcb3a19-1479-4829-ab7c-05f2ffff26a9", "p": "pmb7bf72a3233646f7be6b24893405ce13", "u": "rqasxkaukgdnps", "status": 200, "answer_ok": true}
[messages_plain_stream] {"case": "messages_plain_stream", "call_id": "d228fe6f-cc91-47ef-92ed-dfa774759914", "p": "pm08467281940d446c99d6c205418e9e2a", "u": "rqgmsuaxmckmor", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | provider_request | raw_request_copy | metadata_raw_request | served_output_texts | original_response | tokens | cost
chat_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_provider_400 | 400 | None | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args'] | ['original_response'] | ['2 keys, all kept'] | [None] | [None] | [None] | ['<str, 692 chars>'] | [53] | [7.725000000000001e-05]
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 71 chars>'] | [57] | [8.025e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | ['0 keys, all kept'] | [None] | [None] | [None] | ['<str, 2574 chars>'] | [59] | [8.55e-05]
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['5 keys, all kept'] | [None] | [None] | ['tuple'] | [None] | [59] | [8.55e-05]
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [60] | [8.999999999999999e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['2 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 691 chars>'] | [53] | [7.35e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 71 chars>'] | [58] | [7.725000000000001e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['0 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 2575 chars>'] | [59] | [8.925e-05]
responses_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'standard_logging_object'] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [58] | [8.85e-05]
messages_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['5 keys, all kept'] | [None] | [None] | ['tuple'] | [None] | [59] | [8.925e-05]
```

#### stream_reps

```text
$ python -I /tmp/lit11195-qa-stream_reps.py 21600 b5-unset-main /tmp/lit11195-qa-b5-unset-main/stream_reps.json
case | requests | 200s | answer exactly as asked | callback events | served_output_texts present | served_output_texts holds the answer | requests with the prompt in any field | requests with the answer in any other field
chat_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
messages_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
responses_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
chat_header_redaction_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0
messages_header_redaction_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0
chat_plain_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4
messages_plain_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4
```

### After, 0e12dd14f02 (h5-unset-main)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21621}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### cases

```text
$ python -I /tmp/lit11195-qa-cases.py 21620 h5-unset-main /tmp/lit11195-qa-h5-unset-main/cases.json
[chat_nolog] {"status": 200, "answer": "rqgmvhibosfili", "response_id": "chatcmpl-EvGUF7UU7ncdzkv5C7a5Ze9V9hBww", "call_id": "7860e9e7-5dd5-41ec-b65c-8d1aaef66a62", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[chat_nolog_stream] {"status": 200, "answer": "rqndfamzlpqykr"}
[responses_nolog_stream] {"status": 200, "answer": "rqzmvmllpngeqw", "response_id": "resp_CQnfyYZezuC_06m_R3epDZpuySDvksimQNLsFq4bRoHSOQIBeqFfOU6UzuPVJ997BxND0-XmyYBz9NMYFNHMJnTGpjh31qL_QPtpY0bKJn_8Ox0l031f-VGiiTAw0wBZRJSxFMajF3juESkjdsr5Gv9q6waHBDo4YxfIx10L5XYQlA8meo4gCOJyM2I7W6ACA6fIlZ7x0GQ7sluh17JRuiRLUujg8b7FO45Karu6ZwsGHNVEeDvXFtrsfr1bm8XasUoJI0HN4NN4FT887ytW217sXJQ18oY4S4fjb9KeI4X22vuLFxhT4xrKLOCxk4dfCkhyiYE2cVAkgC7
[messages_nolog_stream] {"status": 200, "answer": "rqumsmaxhafoqe", "stop_reason": "end_turn", "usage": {"cache_creation": null, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "inference_geo": null, "input_tokens": 45, "output_tokens": 10, "output_tokens_details": null, "server_tool_use": null, "service_tier": null, "speed": null}}
[tool_call_nolog] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rqqmbhpabdpnpt\"}"]], "answer": "[\"{\\\"city\\\":\\\"rqqmbhpabdpnpt\\\"}\"]", "call_id": "77f2000c-852b-4467-b7d2-187cab6e7b96", "tool_desc_marker": "td2f3f6bb66d6845b68c2f8bc26100e248"}
[tool_call_redaction_header] {"status": 200, "tool_calls": [["get_weather", "{\"city\":\"rquesdgojnddgf\"}"]], "answer": "[\"{\\\"city\\\":\\\"rquesdgojnddgf\\\"}\"]", "call_id": "02c7b32f-9c08-4c63-b3a6-c009e56aade2", "tool_desc_marker": "td2f3f6bb66d6845b68c2f8bc26100e248"}
[team_key_nolog] {"status": 200, "answer": "rqqnikpyvdanmm", "response_id": "chatcmpl-EvGULosmjA4KO1Sf8abm1BUTkjOFS", "call_id": "dee2d2d2-8123-41fa-a18c-fe2db28af76a", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_miss] {"status": 200, "answer": "rqfspzbmbdutux", "response_id": "chatcmpl-EvGUL9VZiEZ9BGGGTKjIXWYbO2oqo", "call_id": "ea9e6e1b-9c1f-4269-8122-cf3ea7be2fc4", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_nolog_hit_after_nolog] {"status": 200, "answer": "rqfspzbmbdutux", "response_id": "chatcmpl-EvGUPXYWqTHa8nXFLEc3neYNoParn", "call_id": "2501275a-e7ee-4028-aa0f-480220cd0834", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_hit_after_nolog] {"status": 200, "answer": "rqfspzbmbdutux", "response_id": "chatcmpl-EvGUQnN3WMucNjuiKYztJEaxlblLH", "call_id": "9e3bd89c-f828-4238-938d-838271276b90", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mod
[cache_plain_miss] {"status": 200, "answer": "rqmrjosifqy pco", "response_id": "chatcmpl-EvGURWIx2BR4bOIAlxBXa1AtbbP61", "call_id": "6d7b7a65-29cd-43e5-ada7-b78833b17653", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mo
[cache_nolog_hit_after_plain] {"status": 200, "answer": "rqmrjosifqy pco", "response_id": "chatcmpl-EvGUVmO8mrdFVKgqibjnXxUjeDjoE", "call_id": "872a376c-d83a-49c0-92a5-36a378d5f09b", "cache_key": null, "litellm_headers": ["x-litellm-attempted-fallbacks", "x-litellm-attempted-retries", "x-litellm-call-id", "x-litellm-callback-duration-ms", "x-litellm-key-spend", "x-litellm-model-api-base", "x-litellm-model-group", "x-litellm-mo
[followup_native_nolog] {"status": [200, 200], "answer": "rqxugxjaqltpcn", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_nolog] {"status": [200, 200], "answer": "rqdgqufchfqijn", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
[followup_chat_route_plain] {"status": [200, 200], "answer": "rqejrroljpsqvc", "turn1_answer": "ok", "turn2_error": null, "turn1_error": null, "turn2_recalled": true}
case | status | client_answer_ok | sink_events | sink_status | sink_prompt | sink_answer | sink_redacted | sink_cache_hit | prom_requests | prom_spend | trace_alias | trace_prompt | trace_answer | spend_rows | spend_prompt | spend_answer | spend_redacted | spend_no_log
chat_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
chat_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
responses_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
messages_nolog_stream | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
tool_call_redaction_header | 200 | True | 1 | ['success'] | False | False | True | ['None'] | 1.0 | 0.000246 | True | True | True | 1 | False | False | True | ['None']
team_key_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_miss | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_nolog_hit_after_nolog | 200 | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | True | False | ['True']
cache_plain_hit_after_nolog | 200 | True | 1 | ['success'] | True | True | False | ['None'] | 1.0 | 7.65e-05 | True | True | True | 1 | True | True | False | ['None']
cache_plain_miss | 200 | False | 1 | ['success'] | True | False | False | ['None'] | 1.0 | 7.95e-05 | True | True | False | 1 | True | False | False | ['None']
cache_nolog_hit_after_plain | 200 | False | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 1 | True | False | False | ['True']
followup_native_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_nolog | [200, 200] | True | 0 | [] | False | False | False | [] | 0 | 0 | True | False | False | 2 | True | True | False | ['True']
followup_chat_route_plain | [200, 200] | True | 2 | ['success'] | True | True | False | ['None'] | 2.0 | 0.0 | True | True | True | 2 | True | True | False | ['None']
chat_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUF7UU7ncdzkv5C7a5Ze9V9hBww", "spend": 7.65e-05, "call_id": "7860e9e7-5dd5-41ec-b65c-8d1aaef66a62", "spend_request_ids": ["chatcmpl-EvGUF7UU7ncdzkv5C7a5Ze9V9hBww"]}
chat_nolog_stream {"spend": 8.625e-05, "spend_request_ids": ["chatcmpl-EvGUGufEOIqIgBhshQGy0Vwmv3Z2k"]}
responses_nolog_stream {"response_id": "resp_CQnfyYZezuC_06m_R3epDZpuySDvksimQNLsFq4bRoHSOQIBeqFfOU6UzuPVJ997BxND0-XmyYBz9NMYFNHMJnTGpjh31qL_QPtpY0bKJn_8Ox0l031f-VGiiTAw0wBZRJSxFMajF3juESkjdsr5Gv9q6waHBDo4YxfIx10L5XYQlA8meo4gCOJyM2I7W6ACA6fIlZ7x0GQ7sluh17JRuiRLUujg8b7FO45Karu6ZwsGHNVEeDvXFtrsfr1bm8XasUoJI0HN4NN4FT887ytW217sXJQ18oY4S4fjb9KeI4X22vuLFxhT4xrKLOCxk4dfCkhyiYE2cVAkgC7VR_eluKwZbMplL92cU3ew8kGk7tqECnqODpwIvopy2CwSUI-21t5UIA4uKVDtHgdv9CwcMETEpJA1aoY9Glj-J7AWfizlZ2g3SyfV-PqnctglaIQEd_DiCw8ws6IEl0Wa1YFN7uYl20fsJhs1crDCNt8kNjhQkBocfzKshJ4YJX9hBfEQLElvVK9wXzlY4s8qmxuheUJD2tKHp6Y=", "spend": 8.85e-05, "spend_reque
messages_nolog_stream {"spend": 7.875e-05, "spend_request_ids": ["msg_54262dba-559a-4d0b-bbb4-cb2d9f10c49b"]}
tool_call_nolog {"sink_tool_desc": false, "spend": 0.0002415, "call_id": "77f2000c-852b-4467-b7d2-187cab6e7b96", "spend_request_ids": ["chatcmpl-EvGUJY1IECztgmIh9bQP7OldwgnZA"]}
tool_call_redaction_header {"sink_tool_desc": true, "spend": 0.000246, "call_id": "02c7b32f-9c08-4c63-b3a6-c009e56aade2", "spend_request_ids": ["chatcmpl-EvGUKTTZbUYBoASzvJEG3IdsJErXY"]}
team_key_nolog {"cache_key": null, "response_id": "chatcmpl-EvGULosmjA4KO1Sf8abm1BUTkjOFS", "team_spend": 7.8e-05, "spend": 7.8e-05, "call_id": "dee2d2d2-8123-41fa-a18c-fe2db28af76a", "spend_request_ids": ["chatcmpl-EvGULosmjA4KO1Sf8abm1BUTkjOFS"]}
cache_nolog_miss {"cache_key": null, "response_id": "chatcmpl-EvGUL9VZiEZ9BGGGTKjIXWYbO2oqo", "spend": 7.65e-05, "call_id": "ea9e6e1b-9c1f-4269-8122-cf3ea7be2fc4", "spend_request_ids": ["chatcmpl-EvGUL9VZiEZ9BGGGTKjIXWYbO2oqo"]}
cache_nolog_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUPXYWqTHa8nXFLEc3neYNoParn", "spend": 7.65e-05, "call_id": "2501275a-e7ee-4028-aa0f-480220cd0834", "spend_request_ids": ["chatcmpl-EvGUPXYWqTHa8nXFLEc3neYNoParn"]}
cache_plain_hit_after_nolog {"cache_key": null, "response_id": "chatcmpl-EvGUQnN3WMucNjuiKYztJEaxlblLH", "spend": 7.65e-05, "call_id": "9e3bd89c-f828-4238-938d-838271276b90", "spend_request_ids": ["chatcmpl-EvGUQnN3WMucNjuiKYztJEaxlblLH"]}
cache_plain_miss {"cache_key": null, "response_id": "chatcmpl-EvGURWIx2BR4bOIAlxBXa1AtbbP61", "spend": 7.95e-05, "call_id": "6d7b7a65-29cd-43e5-ada7-b78833b17653", "spend_request_ids": ["chatcmpl-EvGURWIx2BR4bOIAlxBXa1AtbbP61"]}
cache_nolog_hit_after_plain {"cache_key": null, "response_id": "chatcmpl-EvGUVmO8mrdFVKgqibjnXxUjeDjoE", "spend": 7.95e-05, "call_id": "872a376c-d83a-49c0-92a5-36a378d5f09b", "spend_request_ids": ["chatcmpl-EvGUVmO8mrdFVKgqibjnXxUjeDjoE"]}
followup_native_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0001995, "spend_request_ids": ["resp_29noH0WnVBIWD_hPx-YBhk31TgpP9-YltGVka8UwpfoY3Wy2k5fSWh9ueZtld52_fyLO8mBEeYDeqBF3QrnpMW-dfTD0EGlhaEgS8qV8SVdiWkHvtzhDMNGqQWqZ0FwOZ99HNO44VRlVitR516WmrfZRUd2aMBhq9vq268m6AoVax95gRY2XLF5PmlsxCRAsyQWkfdylF8FI2vmjUsABjqdtVvEcIR0dmL_BFlCXn6KdsJBV6il5kB8ONT7mJwovbrHVPwRYM_Xs30yQ6V0-FA1xu2WnvePYgxxDI2NruSRFEjG-d1Y9zl7_EluW79HgmLA-vW9OyLZw4klrc6pu2ime3Fdw_nNNwtqT8mfXFRibJJkI8PdiblVyq3vAhrBgV7QJDUkte8Dtjpwh94TpspzvC1RUm6xV2V1KUewOd0Z91IAvy8gYkL_5zsnjpqwQiO0SgtBLDuBfVWZTGmCa5kYn-4ZE0-dM4eoIP7v0vpQ_kOZHhBMGH7u2dg
followup_chat_route_nolog {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvGUonbwMZTkefnjMf0ram72eUMxK", "chatcmpl-EvGUf6yAS76vguoYnmipMgB19F6Mx"]}
followup_chat_route_plain {"turn2_recalled": true, "turn2_error": null, "spend": 0.0, "spend_request_ids": ["chatcmpl-EvGUxbw4m90VaPCpSbcPwNHptUWSK", "chatcmpl-EvGUp7FDn9d6DCN3ct9N21a6ePVeJ"]}
```

#### cases2

```text
$ python -I /tmp/lit11195-qa-cases2.py 21620 h5-unset-main /tmp/lit11195-qa-h5-unset-main/cases2.json
[cache_a1_nolog_miss] {"case": "cache_a1_nolog_miss", "alias": "qa2-h5-unset-main-cache_seq_a-34358e", "key": "sk-<rig virtual key>", "prompt_marker": "pm3214e6a953194de5b9e7a1d021d598a8", "answer_marker": "rqhthzkpcobael", "status": 200, "answer": "rqhthzkpcobael", "response_id": "chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2
[cache_a2_nolog_hit] {"case": "cache_a2_nolog_hit", "alias": "qa2-h5-unset-main-cache_seq_a-34358e", "key": "sk-<rig virtual key>", "prompt_marker": "pm3214e6a953194de5b9e7a1d021d598a8", "answer_marker": "rqhthzkpcobael", "status": 200, "answer": "rqhthzkpcobael", "response_id": "chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2O
[cache_a3_plain_hit] {"case": "cache_a3_plain_hit", "alias": "qa2-h5-unset-main-cache_seq_a-34358e", "key": "sk-<rig virtual key>", "prompt_marker": "pm3214e6a953194de5b9e7a1d021d598a8", "answer_marker": "rqhthzkpcobael", "status": 200, "answer": "rqhthzkpcobael", "response_id": "chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2O
[cache_b1_plain_miss] {"case": "cache_b1_plain_miss", "alias": "qa2-h5-unset-main-cache_seq_b-70305e", "key": "sk-<rig virtual key>", "prompt_marker": "pm475d14e939a04706ab1a678cfae84249", "answer_marker": "rqcejqhzjzkpqe", "status": 200, "answer": "rqcejqhzjzkpqe", "response_id": "chatcmpl-EvGVdIuP0YcyKfJ7WCWxQOatz
[cache_b2_nolog_hit] {"case": "cache_b2_nolog_hit", "alias": "qa2-h5-unset-main-cache_seq_b-70305e", "key": "sk-<rig virtual key>", "prompt_marker": "pm475d14e939a04706ab1a678cfae84249", "answer_marker": "rqcejqhzjzkpqe", "status": 200, "answer": "rqcejqhzjzkpqe", "response_id": "chatcmpl-EvGVdIuP0YcyKfJ7WCWxQOatzJ
[followup_chat_route_header] {"case": "followup_chat_route_header", "alias": "qa2-h5-unset-main-followup_chat_route_header-9aa706", "key": "sk-<rig virtual key>", "prompt_marker": "pmf86e599dfd0a4bf5b53749fbaa28e486", "answer_marker": "rqtfdvrrdmvoxg", "status": [200, 400], "answer": null, "turn2_error": "Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_yyTzi0n7zHbLmMfPwp-lIj_Vj4O177wXwHG-JqK5QF
case | status | client_answer_ok | response_id | cache_key_header | sink_events | sink_prompt | sink_answer | sink_redacted | sink_cache_hit
cache_a1_nolog_miss | 200 | True | chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2OZsM | False | 0 | False | False | False | []
cache_a2_nolog_hit | 200 | True | chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2OZsM | True | 0 | False | False | False | []
cache_a3_plain_hit | 200 | True | chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2OZsM | True | 1 | True | True | False | [True]
cache_b1_plain_miss | 200 | True | chatcmpl-EvGVdIuP0YcyKfJ7WCWxQOatzJsKh | False | 1 | True | True | False | [None]
cache_b2_nolog_hit | 200 | True | chatcmpl-EvGVdIuP0YcyKfJ7WCWxQOatzJsKh | True | 0 | False | False | False | []
followup_chat_route_header | [200, 400] | False | None | None | 2 | False | False | True | [None, False]
spend rows for qa2-h5-unset-main-cache_seq_a-34358e [{"request_id": "chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2OZsM", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2OZsM_cache_hit1797316859.5102391", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}, {"request_id": "chatcmpl-EvGVUhMwy2djc6z9xWzxseKz2OZsM_cache_hit1797316862.5395975", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": null}]
spend rows for qa2-h5-unset-main-cache_seq_b-70305e [{"request_id": "chatcmpl-EvGVdIuP0YcyKfJ7WCWxQOatzJsKh", "cache_hit": "None", "prompt": true, "answer": true, "redacted": false, "no_log": null}, {"request_id": "chatcmpl-EvGVdIuP0YcyKfJ7WCWxQOatzJsKh_cache_hit1797316869.3290453", "cache_hit": "True", "prompt": true, "answer": true, "redacted": false, "no_log": true}]
spend rows for qa2-h5-unset-main-followup_chat_route_header-9aa706 [{"request_id": "chatcmpl-EvGVkrKPtns1aGvubU7BVA3SvapyC", "cache_hit": "None", "prompt": false, "answer": false, "redacted": true, "no_log": null}, {"request_id": "619942c9-afdd-42fc-9239-603cd1eabd06", "cache_hit": "False", "prompt": false, "answer": false, "redacted": true, "no_log": null}]
followup_chat_route_header turn2: [200, 400] False Error code: 400 - litellm.BadRequestError: Previous response with id 'resp_yyTzi0n7zHbLmMfPwp-lIj_Vj4O177wXwHG-JqK5QFjnbNjkkIrfraiO9pOeNy4NOIusNZ8WGTckXGjtYH2NnyjxkB9B_qlN16xTC_YElgv8LuRHBmgf8jVT_Zi5-
```

#### cb_cases

```text
$ python -I /tmp/lit11195-qa-cb_cases.py 21620 h5-unset-main /tmp/lit11195-qa-h5-unset-main/cb_cases.json
[chat_nolog] {"case": "chat_nolog", "call_id": "4d50c09c-2bb9-4c77-a0eb-cd58b5db81c3", "p": "pm87ca36dff02047aebd0c12e483f11f82", "u": "rqaaynuzxdsrzr", "status": 200, "answer_ok": true}
[chat_nolog_stream] {"case": "chat_nolog_stream", "call_id": "d5ce41e1-031d-46ce-82e3-d7b408f22161", "p": "pm9e368294b26642a3907717600d85d4be", "u": "rqqdkzlbejactm", "status": 200, "answer_ok": true}
[responses_nolog] {"case": "responses_nolog", "call_id": "5a6c322d-ccb0-4ee0-9189-ed20e84fe4fa", "p": "pmd43fd371bf2a4cdb85550b6d792e6d1f", "u": "rqvspvqpyicbxq", "status": 200, "answer_ok": true}
[responses_nolog_stream] {"case": "responses_nolog_stream", "call_id": "f8322fbb-7a0f-4cf9-acfd-4edefb60715f", "p": "pm463fb7ea2f504609b1c419906dda9009", "u": "rqqzuhkapobpxy", "status": 200, "answer_ok": true}
[messages_nolog] {"case": "messages_nolog", "call_id": "ebda5962-6741-430e-a3f9-3852ec48986c", "p": "pmeaec11b3f29c428d8462eb8427afd03a", "u": "rqmtkwwodlpckm", "status": 200, "answer_ok": true}
[messages_nolog_stream] {"case": "messages_nolog_stream", "call_id": "fa7d2bc5-102d-4478-a303-5593bb157867", "p": "pm3aee475deb1b423d960470ddeb69dd2a", "u": "rqjhnharkkgfbm", "status": 200, "answer_ok": true}
[tool_call_nolog] {"case": "tool_call_nolog", "call_id": "939dff8c-4bb5-4b55-9e32-8070ca8161c5", "p": "pm102d8c586bed46ad825c8d2814de0e17", "u": "rqfmckglbuxzos", "status": 200, "answer_ok": true}
[tool_call_nolog_stream] {"case": "tool_call_nolog_stream", "call_id": "55a56337-29bf-4f28-8338-62a2bcd9f6d5", "p": "pm028f6aa25e1944f7ac47bcaf28862963", "u": "rqcshnxqrhrtgj", "status": 200, "answer_ok": true}
[chat_nolog_provider_400] {"case": "chat_nolog_provider_400", "call_id": "03c755e5-db89-49b2-a1ce-b8b8f6e71bf6", "p": "pm0787c0cde32946c2a058ab4557476934", "u": "rqhgtmeegykpwk", "status": 400, "answer_ok": null}
[chat_header_redaction] {"case": "chat_header_redaction", "call_id": "c8d3b9af-0fec-4753-b781-9f4170c01489", "p": "pm957c933464934666bf3590e2e75c28df", "u": "rquyuitjllxcjk", "status": 200, "answer_ok": true}
[chat_header_redaction_stream] {"case": "chat_header_redaction_stream", "call_id": "a8f802b2-e1c2-420d-93dd-0e43a2e33642", "p": "pme4665ecd5fa1459b833193089d7855d3", "u": "rqhtshcfuxgmbb", "status": 200, "answer_ok": true}
[messages_header_redaction] {"case": "messages_header_redaction", "call_id": "a7293900-7665-4f9c-9d29-d6c38840999d", "p": "pm56849659aed64998a2672c06394293ba", "u": "rqvamrxjrvdrjn", "status": 200, "answer_ok": true}
[messages_header_redaction_stream] {"case": "messages_header_redaction_stream", "call_id": "e4844421-36fa-4fa7-bfef-5192794e5280", "p": "pm75385f983f684b1a8693f1e24f231b72", "u": "rqemqbavoxghwe", "status": 200, "answer_ok": true}
[responses_header_redaction_stream] {"case": "responses_header_redaction_stream", "call_id": "49e468ea-6b54-456e-ba94-af1eada622fb", "p": "pm1d19f907b89546738d2864c031246893", "u": "rqbsiwunhkjkrt", "status": 200, "answer_ok": true}
[chat_plain] {"case": "chat_plain", "call_id": "bf7acc3b-6983-4852-a06a-b0f022511831", "p": "pmf3727e253a8b49dda284f023881e456e", "u": "rqtwwelsdqhzkx", "status": 200, "answer_ok": true}
[chat_plain_stream] {"case": "chat_plain_stream", "call_id": "e591c5ac-c55c-4f98-96c6-7bfc46ffa77b", "p": "pm26943ccafec8486ab6550a339046cd6d", "u": "rqijbfcwzgqplv", "status": 200, "answer_ok": true}
[responses_plain] {"case": "responses_plain", "call_id": "e805919f-e841-444f-9654-06d33fe5717d", "p": "pm65a4c6f4de684fc88f42a8f8e3ba7d9d", "u": "rqfbhanhqwkpvq", "status": 200, "answer_ok": true}
[responses_plain_stream] {"case": "responses_plain_stream", "call_id": "8996c3d9-03d7-4973-8f01-849305cafef9", "p": "pmd02324ed053249c1849ad549e08917a1", "u": "rqcnxvlpatrrzs", "status": 200, "answer_ok": true}
[messages_plain_stream] {"case": "messages_plain_stream", "call_id": "a0db9a33-be35-49e7-ba5c-2d9b6046d339", "p": "pmea1d7cd6757e4394877ef24ebfd820b8", "u": "rqjqxaibmdffdo", "status": 200, "answer_ok": true}
case | status | answer_ok | events | kinds | prompt_fields | answer_fields | provider_request | raw_request_copy | metadata_raw_request | served_output_texts | original_response | tokens | cost
chat_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
responses_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
messages_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
tool_call_nolog_stream | 200 | True | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_nolog_provider_400 | 400 | None | 0 | [] | [] | [] | [] | [] | [] | [] | [] | [] | []
chat_header_redaction | 200 | True | 1 | ['success'] | ['additional_args'] | ['original_response'] | ['2 keys, all kept'] | [None] | [None] | [None] | ['<str, 692 chars>'] | [54] | [8.175000000000001e-05]
chat_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 75 chars>'] | [54] | [7.8e-05]
messages_header_redaction | 200 | True | 1 | ['success'] | [] | ['original_response'] | ['0 keys, all kept'] | [None] | [None] | [None] | ['<str, 2574 chars>'] | [52] | [8.025e-05]
messages_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | ['served_output_texts'] | ['5 keys, all kept'] | [None] | [None] | ['tuple'] | [None] | [57] | [8.400000000000001e-05]
responses_header_redaction_stream | 200 | True | 1 | ['success'] | ['additional_args'] | [] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [56] | [9.075e-05]
chat_plain | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['2 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 692 chars>'] | [56] | [8.325e-05]
chat_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'served_output_texts', 'standard_logging_object'] | ['4 keys, all kept'] | [None] | [None] | ['tuple'] | ['<coroutine, 75 chars>'] | [56] | [8.7e-05]
responses_plain | 200 | True | 1 | ['success'] | ['messages', 'standard_logging_object'] | ['<response_obj>', 'original_response', 'served_output_texts', 'standard_logging_object'] | ['0 keys, all kept'] | [None] | [None] | ['tuple'] | ['<str, 2575 chars>'] | [62] | [8.775e-05]
responses_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'standard_logging_object'] | ['3 keys, all kept'] | [None] | [None] | [None] | [None] | [54] | [8.175000000000001e-05]
messages_plain_stream | 200 | True | 1 | ['success'] | ['additional_args', 'input', 'messages', 'standard_logging_object'] | ['<response_obj>', 'async_complete_streaming_response', 'standard_logging_object'] | ['5 keys, all kept'] | [None] | [None] | [None] | [None] | [57] | [8.400000000000001e-05]
```

#### stream_reps

```text
$ python -I /tmp/lit11195-qa-stream_reps.py 21620 h5-unset-main /tmp/lit11195-qa-h5-unset-main/stream_reps.json
case | requests | 200s | answer exactly as asked | callback events | served_output_texts present | served_output_texts holds the answer | requests with the prompt in any field | requests with the answer in any other field
chat_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
messages_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
responses_nolog_stream | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0
chat_header_redaction_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0
messages_header_redaction_stream | 4 | 4 | 3 | 4 | 4 | 3 | 4 | 0
chat_plain_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4
messages_plain_stream | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4
```

## `no_log_mode: redact`, admin CustomLoggerV2 with `honors_no_log`

### Before, merge base 02108437a48 (b5-redact-v2)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21607}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases

```text
$ python -I /tmp/lit11195-qa-v2_cases.py 21606 b5-redact-v2 /tmp/lit11195-qa-b5-redact-v2/v2_cases.json
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-b5-redact-v2-chat_nolog-ac4244", "p": "pmeb6fbf3dfd124bafafdd1d2d10f6ba92", "status": 200, "call_id": "0903018a-7f83-4e3e-b927-2018b70a9c99", "client": "ok", "secs": 1.2}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-b5-redact-v2-responses_nolog-20ed17", "p": "pmd7fc346a82c54a599d31d66c16d036cc", "status": 200, "call_id": "d464fb85-5ca3-47bd-9105-0899649c8a18", "client": "ok", "secs": 1.1}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-b5-redact-v2-messages_nolog-e11781", "p": "pm50a5608e223542e894b8cdcba43321d2", "status": 200, "call_id": "b8ea0994-46b5-4859-8907-a2c14372a6c6", "client": "ok", "secs": 1.2}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-b5-redact-v2-moderation_nolog-acfe87", "p": "pm53fb8b9bcaba46a291f18d1df8d9b1ac", "status": 200, "call_id": "375ee627-e966-4470-a248-b89e5d0c979d", "client": "flagged=False", "secs": 1.1}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-b5-redact-v2-image_nolog-083927", "p": "pm209d78568a254eadb1b87f47c991a438", "status": 200, "call_id": "311d480b-170f-4239-b9c7-69a40447d7f5", "client": "image b64 2349072 chars", "secs": 13.5}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-b5-redact-v2-chat_plain-acffe1", "p": "pm90c57b3789904106bba1f7a682695932", "status": 200, "call_id": "97dd96b3-870b-428f-9396-7b9366ca8a84", "client": "ok", "secs": 1.0}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-b5-redact-v2-moderation_plain-d616af", "p": "pm746f22ad11394a12b3e9c6ed507e1198", "status": 200, "call_id": "162fa4e6-4d60-4247-bc51-6ea7264f13f2", "client": "flagged=False", "secs": 0.5}
[image_plain] {"case": "image_plain", "alias": "qa-v2-b5-redact-v2-image_plain-11e12c", "p": "pm4a2cad0b406d4088adabaf6ce9103e9d", "status": 200, "call_id": "bd3d8398-5bb9-442a-a1d9-5f781c533ee1", "client": "image b64 2258004 chars", "secs": 12.5}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-b5-redact-v2-moderation_header_redaction-e0b5ab", "p": "pm8e663c38ee8943b58d1fcf309cc2c1df", "status": 200, "call_id": "6d30dd67-e520-4d39-b88c-488b7b3a94ac", "client": "flagged=False", "secs": 0.3}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-b5-redact-v2-image_header_redaction-1986a5", "p": "pmc24e432d11b841e1945002b406fb3d2f", "status": 200, "call_id": "4f67e5af-c8c3-4db0-81dc-f76a2b7175ab", "client": "image b64 2296488 chars", "secs": 12.1}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
responses_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
messages_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
image_nolog | 200 | image b64 2349072 chars | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2258004 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2258562 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2296488 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2297046 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```

### After, 0e12dd14f02 (h5-redact-v2)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21627}
  no_log_mode: redact
general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases

```text
$ python -I /tmp/lit11195-qa-v2_cases.py 21626 h5-redact-v2 /tmp/lit11195-qa-h5-redact-v2/v2_cases.json
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-h5-redact-v2-chat_nolog-059f87", "p": "pm2eb62bb530954d04969ce2c1785376dc", "status": 200, "call_id": "e7f1a4a7-92a7-4906-8f19-68b346f794ea", "client": "ok", "secs": 1.1}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-h5-redact-v2-responses_nolog-6df0e2", "p": "pme17f24ca4cdd4209927ab53447d81ed3", "status": 200, "call_id": "c51c9962-0ad0-4a02-bb0c-dd4be688be37", "client": "ok", "secs": 1.4}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-h5-redact-v2-messages_nolog-152073", "p": "pmb71863b2b5df472285a85f5d151ac627", "status": 200, "call_id": "183da1d5-1c2f-47c1-a2b2-4344f7632fd6", "client": "ok", "secs": 0.9}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-h5-redact-v2-moderation_nolog-1e31f5", "p": "pm36ab41cb49494568a1fcdf3af02454d7", "status": 200, "call_id": "4cf7898e-b2e0-4793-822c-e21f22e17d82", "client": "flagged=False", "secs": 1.0}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-h5-redact-v2-image_nolog-afa16c", "p": "pm9b0d0894a94a46c0a98894764f02da7c", "status": 200, "call_id": "74868120-815d-475c-bc9a-698f75eb5c38", "client": "image b64 2317492 chars", "secs": 11.5}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-h5-redact-v2-chat_plain-a9cd10", "p": "pmab1247ee9bc24ebc9dcb7d7367324b76", "status": 200, "call_id": "f401d915-7c94-4395-9366-4ae671be115f", "client": "ok", "secs": 0.7}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-h5-redact-v2-moderation_plain-f70784", "p": "pmea54580e5bbe4ab1aed2fe24f4b09867", "status": 200, "call_id": "b550b8cf-a493-4f8c-af04-6f4da29faf93", "client": "flagged=False", "secs": 0.2}
[image_plain] {"case": "image_plain", "alias": "qa-v2-h5-redact-v2-image_plain-6c2adc", "p": "pm2e163b118e5c4e72b12f904bb95f2f55", "status": 200, "call_id": "89f02d5c-ad12-473d-a81c-d027a18c9239", "client": "image b64 2316336 chars", "secs": 12.5}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-h5-redact-v2-moderation_header_redaction-761907", "p": "pmbceb823d655d4a59af18af17082935f6", "status": 200, "call_id": "4c9c626f-75d6-4f05-8e83-c15c00dcaf0f", "client": "flagged=False", "secs": 0.3}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-h5-redact-v2-image_header_redaction-1f3941", "p": "pm8fcf0cd67c4f48d4b148b61f04e23566", "status": 200, "call_id": "e6cb3cfb-2a24-45c5-81d1-0926c8fadf82", "client": "image b64 2289148 chars", "secs": 11.0}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [['messages', 'model']] | 1 | False | True | 1 | False | ['True']
responses_nolog | 200 | ok | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [[]] | 1 | False | True | 1 | False | ['True']
messages_nolog | 200 | ok | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [[]] | 1 | False | True | 1 | False | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 1 | [] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['True']
image_nolog | 200 | image b64 2317492 chars | 0 | [] | 1 | [] | ['redacted-by-litellm'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2316336 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2316894 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2289148 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2289706 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```

## `no_log_mode` unset, admin CustomLoggerV2 with `honors_no_log`

### Before, merge base 02108437a48 (b5-unset-v2)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21610}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases

```text
$ python -I /tmp/lit11195-qa-v2_cases.py 21609 b5-unset-v2 /tmp/lit11195-qa-b5-unset-v2/v2_cases.json
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-b5-unset-v2-chat_nolog-466e17", "p": "pm6156ec49630d44cf96346be8cede5a5f", "status": 200, "call_id": "a9d52c63-b3b2-426d-8a1a-27c5a59e4e47", "client": "ok", "secs": 0.8}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-b5-unset-v2-responses_nolog-d7e524", "p": "pm0213ce5438d84624a01ab1d9b6734c06", "status": 200, "call_id": "c9a5b2b5-ab6b-4b10-bd04-12d92b16119b", "client": "ok", "secs": 1.1}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-b5-unset-v2-messages_nolog-59f0dc", "p": "pmf03f9bf7431c42228b64915d91256ac6", "status": 200, "call_id": "e2f6ecc9-5e33-4184-b751-71e33e32eb34", "client": "ok", "secs": 1.5}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-b5-unset-v2-moderation_nolog-245e2e", "p": "pm8df0b52dda7841008885caec584b3389", "status": 200, "call_id": "9748942f-2fda-4fa6-8c69-fb48e2146f39", "client": "flagged=False", "secs": 0.6}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-b5-unset-v2-image_nolog-cbfc35", "p": "pm1570ce418d804684ac8230b8d61317b5", "status": 200, "call_id": "c1f12b16-052d-451e-8c7b-03115a43abcf", "client": "image b64 2180056 chars", "secs": 12.2}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-b5-unset-v2-chat_plain-8b3b5b", "p": "pmb1553c4a4f904b51860fd6a06ecd82d1", "status": 200, "call_id": "21c2862f-2147-4291-98df-422875d79155", "client": "ok", "secs": 1.0}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-b5-unset-v2-moderation_plain-a08014", "p": "pmece045e453614ca5b5a359c3161f1369", "status": 200, "call_id": "25d9d1f1-f27a-4a5c-8640-58191bc6e29e", "client": "flagged=False", "secs": 0.4}
[image_plain] {"case": "image_plain", "alias": "qa-v2-b5-unset-v2-image_plain-e08cf0", "p": "pmcfb912163d4f4c24aaf6a2a5ebb345af", "status": 200, "call_id": "74cbf2f7-b6fb-47f5-b9e0-52e96d8459ed", "client": "image b64 2592156 chars", "secs": 12.6}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-b5-unset-v2-moderation_header_redaction-ca0b7c", "p": "pme7675344101c40eba3ef588d968d2c8f", "status": 200, "call_id": "c98515d8-5f2d-45f9-9bb7-cd90a56e78f5", "client": "flagged=False", "secs": 0.2}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-b5-unset-v2-image_header_redaction-71091b", "p": "pm965b63b013774232959eb39ae7bb5a26", "status": 200, "call_id": "0e50a9a6-8d4c-4158-8f96-de82ac65f4da", "client": "image b64 2271832 chars", "secs": 12.1}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
responses_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
messages_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
image_nolog | 200 | image b64 2180056 chars | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2592156 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2592714 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2271832 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2272390 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```

### After, 0e12dd14f02 (h5-unset-v2)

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
  cache_params: {type: redis, host: 127.0.0.1, port: 21630}

general_settings:
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
```

#### v2_cases

```text
$ python -I /tmp/lit11195-qa-v2_cases.py 21629 h5-unset-v2 /tmp/lit11195-qa-h5-unset-v2/v2_cases.json
[chat_nolog] {"case": "chat_nolog", "alias": "qa-v2-h5-unset-v2-chat_nolog-f9aede", "p": "pm133b35f970584660b6ed788d853fd3f9", "status": 200, "call_id": "8a69e7a8-b45b-4402-b184-633d928d693b", "client": "ok", "secs": 1.2}
[responses_nolog] {"case": "responses_nolog", "alias": "qa-v2-h5-unset-v2-responses_nolog-7c67cb", "p": "pmabc5e59bbae14ebe83b020ae5e8050bc", "status": 200, "call_id": "e8081137-e0c7-4196-bedd-811d1d266784", "client": "ok", "secs": 1.1}
[messages_nolog] {"case": "messages_nolog", "alias": "qa-v2-h5-unset-v2-messages_nolog-b784e7", "p": "pm4dcb4abb3d7a483b82cb44b7274d146a", "status": 200, "call_id": "c379770a-f604-4cc3-9ace-ffcbbe0955b8", "client": "ok", "secs": 1.0}
[moderation_nolog] {"case": "moderation_nolog", "alias": "qa-v2-h5-unset-v2-moderation_nolog-ba8108", "p": "pm60b0bef57f9d4ea8a3bf97f1a0b32c0f", "status": 200, "call_id": "c98709e5-a513-41cf-8298-23c338f4d98e", "client": "flagged=False", "secs": 1.4}
[image_nolog] {"case": "image_nolog", "alias": "qa-v2-h5-unset-v2-image_nolog-a62a57", "p": "pmfcd7a906ffea4132b45a3ad55a5f5113", "status": 200, "call_id": "cda134b3-31d2-4fdb-aa3c-de63655c4ecd", "client": "image b64 2249148 chars", "secs": 13.3}
[chat_plain] {"case": "chat_plain", "alias": "qa-v2-h5-unset-v2-chat_plain-eecdc7", "p": "pm28cde105211a406dbb1ff924e0bf5cc2", "status": 200, "call_id": "2d6744cb-1bb5-4202-8958-68921cc09c0a", "client": "ok", "secs": 0.6}
[moderation_plain] {"case": "moderation_plain", "alias": "qa-v2-h5-unset-v2-moderation_plain-7ddbac", "p": "pm9c204e9cd55e4bfcb7f46f42165ab14c", "status": 200, "call_id": "50e5bd9e-ba7c-461f-ad87-53fa19de9b47", "client": "flagged=False", "secs": 0.2}
[image_plain] {"case": "image_plain", "alias": "qa-v2-h5-unset-v2-image_plain-9ee49e", "p": "pmb865c9c97be54d8da26d19a56f2a5a20", "status": 200, "call_id": "913084cb-9a2e-4aaa-b85f-1c33b39c07a7", "client": "image b64 2327180 chars", "secs": 11.5}
[moderation_header_redaction] {"case": "moderation_header_redaction", "alias": "qa-v2-h5-unset-v2-moderation_header_redaction-c21307", "p": "pmbf9039d74dc44245a6c74f0e7cf3f154", "status": 200, "call_id": "b7e0e584-98ba-4d4b-be62-9d088d9f82a9", "client": "flagged=False", "secs": 0.4}
[image_header_redaction] {"case": "image_header_redaction", "alias": "qa-v2-h5-unset-v2-image_header_redaction-2c353c", "p": "pme848460c67eb4f82afaaa19b7a4651a3", "status": 200, "call_id": "3d6d19b2-0d1a-475f-b962-964bc5f01511", "client": "image b64 2247568 chars", "secs": 10.8}
case | status | client | v2_events | v2_outcome | cb_events | cb_prompt_fields | cb_original_response | cb_complete_input_dict_keys | sink_events | sink_prompt | sink_redacted | spend_rows | spend_prompt | spend_no_log
chat_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
responses_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
messages_nolog | 200 | ok | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
moderation_nolog | 200 | flagged=False | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
image_nolog | 200 | image b64 2249148 chars | 0 | [] | 0 | [] | [] | [] | 0 | False | False | 1 | True | ['True']
chat_plain | 200 | ok | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 679 chars>'] | [['messages', 'model']] | 1 | True | False | 1 | True | ['None']
moderation_plain | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | [None] | [['input', 'model']] | 1 | True | False | 1 | True | ['None']
image_plain | 200 | image b64 2327180 chars | 1 | ['Outcome.success'] | 1 | ['additional_args', 'input', 'litellm_params', 'messages', 'standard_logging_object'] | ['<str, 2327738 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | True | False | 1 | True | ['None']
moderation_header_redaction | 200 | flagged=False | 1 | ['Outcome.success'] | 1 | ['additional_args'] | [None] | [['input', 'model']] | 1 | False | True | 1 | False | ['None']
image_header_redaction | 200 | image b64 2247568 chars | 1 | ['Outcome.success'] | 1 | ['additional_args'] | ['<str, 2248126 chars>'] | [['model', 'prompt', 'quality', 'size']] | 1 | False | True | 1 | False | ['None']
```
