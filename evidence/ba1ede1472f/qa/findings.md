## 1. The in-repo OTel v2 README contradicted the behavior at ba1ede1472f (documentation only; resolved at 522cb838682, no longer blocks PASS)

`litellm/integrations/otel/README.md` (changed by this PR) says, at ba1ede1472f lines 206-209:

> LiteLLM's request trace ID still takes the `traceparent` trace ID, as it does with the flag off, and so do the spend log's fallback session, the `missing_session_id: generate` session, the `langfuse` callback's trace ID, the ClickHouse spend log's `trace_id` and `span_id`, New Relic events and A2A's `X-LiteLLM-Trace-Id`.

Since ef87750b0e6, `litellm_pre_call_utils.py` skips the `traceparent` fallback when the flag is on (`if "litellm_trace_id" not in data and not _ignores_context_propagation():`), so the trace ID comes from the proxy's own server span. The README sentence was never updated, and it now says the opposite of what the proxy does and of what BerriAI/litellm-docs#3710 says ("LiteLLM's own request trace ID ignores the caller's `traceparent` too and takes the trace ID of the proxy's server span").

Reproduction: the headline case, with `LITELLM_OTEL_V2=true` and `OTEL_IGNORE_CONTEXT_PROPAGATION: "true"` in the config's `environment_variables`. A client app sends a chat request through the OpenAI SDK with its own span and baggage (`client_app.py`). Then read `/spend/logs`:

```
$ cvenv/bin/python client_app.py http://127.0.0.1:24171 f9857f3a          # head ba1ede1472f
app trace id:        6edb8c4c7f6bc15f6c5ef73db8297810
traceresponse:       00-a5fdeb41c2b9f629be4067b0ed183f7a-910e7dde4349bc73-03
$ curl -s 'http://127.0.0.1:24171/spend/logs?request_id=9ba37cc9-50d8-4ea4-83e4-bfbb39ba38ff' -H "Authorization: Bearer $MK" | ...
{'session_id': 'a5fdeb41c2b9f629be4067b0ed183f7a', 'end_user': 'enduser-f9857f3a', 'team_id': 'qa87-team-head'}
```

- The spend log's fallback session (no session in the request apart from the caller's baggage, which the flag ignores) is the proxy's trace ID `a5fdeb41…`, the one the `traceresponse` names. It is not the caller's `traceparent` trace ID `6edb8c4c…`, which the README says it should be. Every flag-on chat-type case shows the same thing, env var and config alike: 10 cases per leg in `cases/cmp-env2.txt` and `cases/cmp-cfg.txt` read "spend session proxy trace", where base reads the baggage session.
- With `missing_session_id: generate`, the minted session is the proxy's trace ID on head and not the caller's (`cases/report-generate.txt`, `head-gen` rows: "spend_session=proxy trace (=traceresponse)").
- With the `langfuse` (SDK) callback, Langfuse has the trace under the proxy's trace ID (200) and nothing under the caller's (404) on head (`cases/report-generate.txt`, `head-gen chat` / `sdk_openai_chat`).
- On base e7a5ed113ae (OTel v2 never reads the flag), the session is the caller's baggage `session.id` and the Langfuse trace is the caller's trace ID. Base does not contradict its own README, because the README's flag text is new in this PR.

Effect: none on runtime. At ba1ede1472f, the in-repo README told a reader the opposite of the shipped behavior for the spend log session, the generated session, the Langfuse callback trace and A2A.

Resolution, verified at 522cb838682. Commits 7d1a7e14ad7 and 522cb838682 change only `litellm/integrations/otel/README.md` (`git diff ba1ede1472f 522cb838682 --stat` shows 1 file, +4 -3), and the production-pathspec diff of each commit is empty. The new paragraph says the request trace ID, the spend log fallback session, the `generate` session, the `langfuse` callback's trace and A2A's `X-LiteLLM-Trace-Id` take the proxy's new trace ID. That matches this run for the first four; A2A was not exercised. It also says the ClickHouse spend log and New Relic events still read the caller's `traceparent`.

To check the New Relic part, which no account was available to observe, a user-written success callback ran `NewRelicLogger._get_trace_context` unchanged on the live kwargs. Both trees ran with `LITELLM_OTEL_V2=true` and `OTEL_IGNORE_CONTEXT_PROPAGATION=true` and the `otel` callback (`cases/newrelic-trace-source.txt`):

- base: caller trace `8f9c2688…`, `traceresponse` `8f9c2688…`, StandardLoggingPayload `trace_id` `8f9c2688…`, New Relic trace ID `8f9c2688…`
- head: caller trace `b1a22278…`, `traceresponse` `bca71ad8…`, StandardLoggingPayload `trace_id` `bca71ad8…`, New Relic trace ID `b1a22278…` (the caller's, read from the `traceparent` header in `metadata.headers`)

So the new README and BerriAI/litellm-docs#3710 at f16b0bf, which now says the same, match the behavior.

## Observations that do not block PASS

- Worker recycling on the shared VM. The VM runs `earlyoom -r 3600`, and other agents' rigs kept available memory near its threshold. In the first env var round, workers on both trees got SIGTERMs, and the spans of requests in flight were lost on both trees alike. That round was discarded and rerun as `env2`, which matched the config legs in 66 of 66 per-side rows. Every counted round printed `[]` (no worker deaths) in `cases/pair-*.out` and `cases/stress.out`.
- Unit gate at head on the VM. The 7 test files this PR touches plus `tests/unit/integrations/otel/` gave 4945 passed, 1 skipped and 10 failed at `-n 4`, `--timeout=300`, on a host at load average 38. Run serially, 9 of the 10 passed. The tenth, `test_otel_v2_destinations.py::test_shared_exclusion_scope_routes_the_same_list[all-clears-null-arize]`, fails only when it runs together with the other nine, and it fails the same way on base e7a5ed113ae (order-dependent and pre-existing). In isolation it passes on both trees (45 passed). None of the 10 is a test this PR adds.
- A test harness artifact, fixed before the counted rounds. An early driver instrumented the global `httpx` client with `HTTPXClientInstrumentor().instrument()`. That overwrote the `traceparent` of every later request and briefly looked like `/relay/preserve` sending a foreign trace. After instrumenting only the SDK's client, `/relay/preserve` sent the caller's `traceparent` byte for byte on 40 of 40 probes, and in the steady load on 755 of 755 requests on base and 750 of 750 on head.
- An MCP `_meta` read that was corrected. The proxy opens an upstream MCP session per call. The `_meta` baggage the MCP server receives rides on the upstream `initialize` message, not on `tools/call`. Read correctly (`cases/mcp-table.txt`), head with the flag on sends only LiteLLM's own entries (`litellm.team.id`, `litellm.team.alias`, `litellm.api_key.hash`, `litellm.metadata.user_api_key_alias`, `gen_ai.request.model`), as the PR describes. Base sends those plus the caller's `user.id`, `session.id` and `qa.tenant`. No defect.
- `/v1/models` p50 in the one-shot steady load was 25.1 ms on base and 32.0 ms on head (p99 141 ms and 134 ms), measured one after the other on a loaded VM. In the interleaved A/B of 4 rounds x 30 s (`cases/overhead.json`), the p50 was 144, 159, 124 and 111 ms on base and 89, 88, 133 and 119 ms on head, with 0 errors on either tree. The PR adds no measurable overhead.
- Spike chat p50 was 40.0 s on base and 10.9 s on head. These were 50 concurrent real OpenAI calls, the variance is upstream, and every request on both trees answered 200.
- What a custom callback sees depends on the callback list, on both trees. With `callbacks: [otel, langfuse, <custom>]`, a user callback found no `traceparent` in `litellm_params.metadata.headers` on base and on head. With `[otel, <custom>]`, it found the caller's `traceparent` on both trees. This PR does not cause or change it, and New Relic in a mixed callback list was not measured.
