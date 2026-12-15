```
case | status | sink_events | sink_status | sink_has_prompt | prom_requests | prom_failures | prom_spend | otel_has_alias | otel_has_prompt | spend_rows | spend_has_prompt | api_rows | api_has_prompt | api_spend | api_stored_no_log | key_spend
chat_plain | 200 | 1 | ['success'] | True | 1.0 | 0 | 4.125e-05 | True | False | 1 | t | 1 | True | 4.125e-05 | ['None'] | 4.125e-05
chat_nolog | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.125e-05 | True | False | 1 | f | 1 | False | 4.125e-05 | ['True'] | 4.125e-05
chat_nolog_stream | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.05e-05 | True | False | 1 | f | 1 | False | 4.05e-05 | ['True'] | 4.05e-05
messages_nolog | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.575e-05 | True | False | 1 | f | 1 | False | 4.575e-05 | ['True'] | 4.575e-05
messages_nolog_stream | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.575e-05 | True | False | 1 | f | 1 | False | 4.575e-05 | ['True'] | 4.575e-05
responses_nolog | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.65e-05 | True | False | 1 | f | 1 | False | 4.65e-05 | ['True'] | 4.650000000000001e-05
embeddings_nolog | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.4e-07 | True | False | 1 | f | 1 | False | 4.4e-07 | ['True'] | 4.4e-07
chat_nolog_false | 200 | 1 | ['success'] | True | 1.0 | 0 | 4.125e-05 | True | False | 1 | t | 1 | True | 4.125e-05 | ['False'] | 4.125e-05
chat_nolog_redaction_optout_header | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.275e-05 | True | False | 1 | f | 1 | False | 4.275e-05 | ['True'] | 4.275e-05
chat_nolog_disable_sink | 200 | 0 | [] | False | 1.0 | 0 | 4.2e-05 | True | False | 1 | f | 1 | False | 4.2e-05 | ['True'] | 4.2e-05
chat_plain_disable_sink | 200 | 0 | [] | False | 1.0 | 0 | 3.975e-05 | True | False | 1 | t | 1 | True | 3.975e-05 | ['None'] | 3.975e-05
chat_nolog_upstream_400 | 400 | 1 | ['failure'] | False | 0 | 1.0 | 0 | True | False | 1 | f | 1 | False | 0.0 | ['True'] | 0
chat_redaction_header | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.125e-05 | True | False | 1 | f | 1 | False | 4.125e-05 | ['None'] | 4.125e-05
chat_redaction_header_upstream_400 | 400 | 1 | ['failure'] | False | 0 | 1.0 | 0 | True | False | 1 | f | 1 | False | 0.0 | ['None'] | 0
chat_plain_upstream_400 | 400 | 1 | ['failure'] | True | 0 | 1.0 | 0 | True | False | 1 | t | 1 | True | 0.0 | ['None'] | 0
chat_nolog_optout_allowed_key | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.275e-05 | True | False | 1 | f | 1 | False | 4.275e-05 | ['True'] | 4.275e-05
chat_redaction_header_optout_allowed_key | 200 | 1 | ['success'] | True | 1.0 | 0 | 4.125e-05 | True | False | 1 | t | 1 | True | 4.125e-05 | ['None'] | 4.125e-05
chat_key_redaction | 200 | 1 | ['success'] | False | 1.0 | 0 | 4.275e-05 | True | False | 1 | f | 1 | False | 4.275e-05 | ['None'] | 4.275e-05
chat_key_redaction_upstream_400 | 400 | 1 | ['failure'] | False | 0 | 1.0 | 0 | True | False | 1 | t | 1 | True | 0.0 | ['None'] | 0
chat_nolog_stream_upstream_400 | 400 | 1 | ['failure'] | False | 0 | 1.0 | 0 | True | False | 1 | f | 1 | False | 0.0 | ['True'] | 0
chat_nolog_model_denied | 403 | 1 | ['failure'] | True | 0 | 1.0 | 0 | True | False | 1 | f | 1 | False | 0.0 | ['None'] | 0
chat_plain_model_denied | 403 | 1 | ['failure'] | True | 0 | 1.0 | 0 | True | False | 1 | f | 1 | False | 0.0 | ['None'] | 0
chat_nolog_rate_limited | 429 | 1 | ['failure'] | False | 1.0 | 1.0 | 4.125e-05 | True | False | 2 | f | 1 | False | 0.0 | ['None'] | 4.125e-05
chat_plain_rate_limited | 429 | 1 | ['failure'] | False | 1.0 | 1.0 | 4.275e-05 | True | False | 2 | f | 1 | False | 0.0 | ['None'] | 4.275e-05
chat_client_body_redaction_upstream_400 | 401 | 0 | [] | False | 0 | 0 | 0 | False | False | 0 |  | 0 | False | 0 | [] | 0
```
