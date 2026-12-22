## 1. The in-repo OTel v2 README contradicts the behavior at this head (blocks PASS under the "no known issues" bar; documentation only)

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

Effect: none on runtime. A reader of the in-repo README is told the opposite of the shipped behavior for the spend log session, the generated session, the Langfuse callback trace, New Relic and A2A. The fix is a README edit that matches the docs PR wording. The ClickHouse clause may stay, since ClickHouse reads the header itself.

## Observations that do not block PASS

- Worker recycling on the shared VM. The VM runs `earlyoom -r 3600`, and other agents' rigs kept available memory near its threshold. In the first env var round, workers on both trees got SIGTERMs, and the spans of requests in flight were lost on both trees alike. That round was discarded and rerun as `env2`, which matched the config legs in 66 of 66 per-side rows. Every counted round printed `[]` (no worker deaths) in `cases/pair-*.out` and `cases/stress.out`.
- Unit gate at head on the VM. The 7 test files this PR touches plus `tests/unit/integrations/otel/` gave 4945 passed, 1 skipped and 10 failed at `-n 4`, `--timeout=300`, on a host at load average 38. Run serially, 9 of the 10 passed. The tenth, `test_otel_v2_destinations.py::test_shared_exclusion_scope_routes_the_same_list[all-clears-null-arize]`, fails only when it runs together with the other nine, and it fails the same way on base e7a5ed113ae (order-dependent and pre-existing). In isolation it passes on both trees (45 passed). None of the 10 is a test this PR adds.
- A test harness artifact, fixed before the counted rounds. An early driver instrumented the global `httpx` client with `HTTPXClientInstrumentor().instrument()`. That overwrote the `traceparent` of every later request and briefly looked like `/relay/preserve` sending a foreign trace. After instrumenting only the SDK's client, `/relay/preserve` sent the caller's `traceparent` byte for byte on 40 of 40 probes and on 1500 of 1500 load requests (750 per tree).
- An MCP `_meta` read that was corrected. The proxy opens an upstream MCP session per call. The `_meta` baggage the MCP server receives rides on the upstream `initialize` message, not on `tools/call`. Read correctly (`cases/mcp-table.txt`), head with the flag on sends only LiteLLM's own entries (`litellm.team.id`, `litellm.team.alias`, `litellm.api_key.hash`, `litellm.metadata.user_api_key_alias`, `gen_ai.request.model`), as the PR describes. Base sends those plus the caller's `user.id`, `session.id` and `qa.tenant`. No defect.
- `/v1/models` p50 in the one-shot steady load was 25.1 ms on base and 32.0 ms on head (p99 141 ms and 134 ms), measured one after the other on a loaded VM. In the interleaved A/B of 4 rounds x 30 s (`cases/overhead.json`), the p50 was 144, 159, 124 and 111 ms on base and 89, 88, 133 and 119 ms on head, with 0 errors on either tree. The PR adds no measurable overhead.
- Spike chat p50 was 40.0 s on base and 10.9 s on head. These were 50 concurrent real OpenAI calls, the variance is upstream, and every request on both trees answered 200.
