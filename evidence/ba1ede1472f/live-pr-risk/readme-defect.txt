litellm/integrations/otel/README.md at ba1ede1472f, lines 206-209, describes the flag-on behavior:
  "LiteLLM's request trace ID still takes the `traceparent` trace ID, as it does with the flag off, and so do the
   spend log's fallback session, the `missing_session_id: generate` session, the `langfuse` callback's trace ID, the
   ClickHouse spend log's `trace_id` and `span_id`, New Relic events and A2A's `X-LiteLLM-Trace-Id`."

Commit ef87750b0e6 changed that behavior and left the paragraph as it was. Observed at ba1ede1472f with LITELLM_OTEL_V2=true
and OTEL_IGNORE_CONTEXT_PROPAGATION: "true" set in config environment_variables (leg cfg-main / cfg-session-generate),
with base e7a5ed113ae under the same config:

1) POST /v1/chat/completions with traceparent only (cell chat_tp_only), then GET /spend/logs?request_id=<x-litellm-call-id>
   base: sent 00-543af2b6ba9da817fed123b2414873f4-8199a87e3b7e3275-01 -> traceresponse 00-543af2b6ba9da817fed123b2414873f4-...,
         spend log session_id = the caller's trace id, langfuse SDK trace = the caller's trace
   head: sent 00-7c5c1fd434be30bdc583085c69952097-1fedc1c704cbea8f-01 -> traceresponse 00-bf7074472eff220d02f59f12c6a1af7a-...-03,
         spend log session_id = bf7074472eff220d02f59f12c6a1af7a (the proxy's trace), langfuse SDK trace = the proxy's trace
2) general_settings.missing_session_id: generate, same request (cell sess_tp_only)
   base: session_id = caller trace 14f0f4985894749da948286402a15034
   head: session_id = proxy trace 7ff4c3c0090faad4e2f143bad61a61df (= traceresponse)
3) POST /a2a/lpra-static/message/send (cell a2a_lpra-static), header the A2A agent received
   base: X-LiteLLM-Trace-Id = caller trace 8d98eba798cb7cc7722a75323204ea70
   head: X-LiteLLM-Trace-Id = proxy trace bace3cd78eeb42a242520c2e86ba5669 (= traceresponse)

Across the flag-on main legs, the langfuse SDK trace moved from the caller's trace to the proxy's on 51 requests (env var)
and 54 requests (config), and every request that sent only a traceparent had its spend session move from the caller's
trace to the proxy's (env 1 of 1, config 2 of 2, generate leg 1 of 1). The PR body's Medium caveat and docs PR #3710 (d73a7ca567e) describe the head behavior correctly. Only the
in-repo README paragraph contradicts it.

Repro by hand on any rig: start head with LITELLM_OTEL_V2=true and OTEL_IGNORE_CONTEXT_PROPAGATION=true, send
  curl -s -D- $P/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -H 'traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01' \
    -d '{"model":"<model>","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}'
  curl -s "$P/spend/logs?request_id=<x-litellm-call-id>" -H "Authorization: Bearer $MASTER" | jq '.[0].session_id'
and compare session_id with the traceresponse trace id (head) and with 4bf92f3577b34da6a3ce929d0e0e4736 (what the README says).
