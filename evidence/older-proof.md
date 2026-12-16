# Older proof for the OTel v2 context propagation change

Moved out of the PR body for its size limit, unchanged.

<details>
<summary>More live legs at b34f920ee15, before the two baggage commits</summary>

4 workers, Jaeger, recorders in front of every upstream, the merge base run from the same tree with the four runtime files swapped back

| Leg | Flag `true` at head | Flag off, head against base |
|---|---|---|
| burst of 40 mixed (chat, chat stream, `/v1/responses`, `/v1/messages`, `forward_headers` relay) | 40 x 200, 40 new traces, 0 spans under caller IDs, upstream never saw a caller trace or `tracestate` | identical burst summary, 58 of 59 single cells identical, the last one a server span name that flips between `POST` and `POST /v1/messages` in every tree |
| A2A agent, plain and with `extra_headers: ["traceparent"]` | plain gets the proxy trace and no `tracestate`, `extra_headers` gets the caller's value unchanged | identical |
| `/vertex_ai` with the caller's own `Authorization`, `/anthropic/v1/messages` plain and streaming | upstream gets the proxy trace and no `tracestate` | identical |
| WebSocket pass-through handshake, `/openai`, `/gemini`, `/cohere` | proxy trace, no `tracestate`, root span | identical |
| `/v1/realtime` against a fake realtime upstream | 101 and `session.created`, root span | identical |
| MCP with the official client and raw JSON-RPC, `_meta` with `baggage: litellm.team.id=team-from-meta` | SDK span under `POST /mcp`, 0 spans in the `_meta` trace, no team ID, MCP upstream gets the proxy trace | identical, the SDK span joins the `_meta` trace on both |
| flag set only in config `environment_variables` | same as the env var | not applicable |
| `TRUE`, `" True "`, `1`, `yes`, empty | the first two ignore the caller, the rest keep it | not applicable |

Every screenshot of this run is in [b34f920](https://github.com/BerriAI/litellm/tree/assets-pr58687/evidence/b34f920)

</details>

<details>
<summary>Audit at b0b62ec927c, 255 cells and 6 chaos legs, 0 failures</summary>

A separate audit ran the merge base e5256ac4abb and b0b62ec927c side by side on a Mac with Postgres, Jaeger, a self-hosted Langfuse 3.227.1 and recorders in front of real OpenAI. It drove chat, `/v1/messages` and `/v1/responses`, streaming and not, through curl and the OpenAI and Anthropic SDKs, sync and async, with the flag unset, `false`, `true` and `TRUE`. Hostile `traceparent` values (malformed, empty, 5 KB, sent twice, all-zero, unsampled), auth and model errors, odd metadata `trace_id` values and `forward_traceparent_to_llm_provider: true` all ran on both sides. Every cell passed. With the flag unset or `false`, head matched base. With it on, the caller's trace held 0 Jaeger spans and 0 Langfuse observations, OpenAI never received the caller's `traceparent`, and the `/anthropic` relay sent the proxy's trace with no `tracestate`, while `x-pass-traceparent` and `forward_traceparent_to_llm_provider` still sent theirs

Chaos, run twice per side: Jaeger and Langfuse stopped and then restarted mid-burst, both paused with SIGSTOP, and one worker killed mid-burst. Every request answered 200, every recovered request landed once in Jaeger and Langfuse, and nothing was duplicated

![Jaeger at head, the proxy span is the root of a new trace](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/audit/ui-head-true_jaeger_proxy_trace_b0b62ec927c.png)

![Jaeger at base with the flag unset, the proxy span inside the caller's trace](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/audit/ui-base-unset_jaeger_proxy_trace_e5256ac4abb.png)

![Whole flow at head with the flag on](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/audit/flow_ui-head-true_b0b62ec927c.webp)

Every screenshot of this run is in [b0b62ec/audit](https://github.com/BerriAI/litellm/tree/assets-pr58687/evidence/b0b62ec/audit)

</details>

<details>
<summary>Stress and POST load at b0b62ec927c, Mac numbers</summary>

| Leg | Before | After |
|---|---|---|
| Load, `/v1/models`, 600 then 2 x 1200 requests at concurrency 50 | all 200, 208 to 287 rps across legs | all 200, same range with no consistent order, 1200 of 1200 new traces with the flag on |
| Spike, 60 concurrent real chats | 60 x 200, 312 spans under caller IDs | 60 x 200, 60 new traces, 0 under caller IDs |
| Chaos, Jaeger stopped during 30 concurrent chats, then restarted | 30 x 200, recovered | 30 x 200, after restart 10 of 10 new traces exported, 0 under caller IDs |

With the flag on, a POST that sends a `traceparent` now has its body read for a Langfuse trace name before auth, as a POST without one already did on main. To price that, each tree ran 2-minute POST chat loads with a fresh `traceparent` and a 1.7 KB body on every request, 32 at a time, against a fixed fake OpenAI upstream so only the proxy is measured, with 4 workers, OTel v2 exporting to Jaeger, and the first 10 seconds left out. Legs ran one at a time in the order base, head, head, base or head, base, base, head. Commands: `run.sh <leg> <tree> <flag>` ([run.sh](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/post-load/run.sh), [drive.py](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/post-load/drive.py), [fake_openai.py](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/post-load/fake_openai.py), [config.yaml](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/post-load/config.yaml)), raw results in [results.json](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b0b62ec/post-load/results.json)

| Leg | Requests, all 200 | rps | p50 ms | p90 ms | p99 ms |
|---|---|---|---|---|---|
| before, flag `true`, run 1 | 47391 | 394.9 | 95.3 | 141.1 | 171.5 |
| before, flag `true`, run 2 | 44956 | 374.6 | 97.6 | 157.9 | 221.6 |
| after, flag `true`, run 1 | 42074 | 350.6 | 90.7 | 181.5 | 234.5 |
| after, flag `true`, run 2 | 48188 | 401.6 | 104.9 | 158.9 | 182.0 |
| before, flag unset, run 1 | 44857 | 373.8 | 119.2 | 166.7 | 201.3 |
| before, flag unset, run 2 | 40465 | 337.2 | 96.5 | 111.4 | 129.7 |
| after, flag unset, run 1 | 48955 | 408.0 | 52.9 | 194.2 | 216.3 |
| after, flag unset, run 2 | 46938 | 391.1 | 117.8 | 158.9 | 196.0 |

No request failed, and there is no consistent order between the trees: two runs of the same tree and flag differ by as much as the trees do. The flag-unset legs were rerun with Jaeger capped at 20000 traces after the first pair ran out of memory in Jaeger, and only the rerun is shown

</details>

## Relay trace context at a807954a501 and relay baggage at 09c6d1864b4

Moved out of the PR body at fff09c31f6f, unchanged. The `/relay/preserve` baggage rows predate fff09c31f6f, which stops `preserve_trace_context` from sending the caller's `baggage` while the flag is on.

### Relay trace context, before (e5256ac4abb) and after (a807954a501)

With the flag in config, a route whose `headers` set a `traceparent`, `tracestate` and `baggage` equal to the caller's sent all three byte for byte after, on `forward_headers: true` and `false` routes, while relays that copy the caller's headers sent the proxy's own trace. With the flag unset, after matched before in every cell

<details>
<summary>Every relay trace cell</summary>

Upstream `traceparent` / `tracestate` / `baggage` on the dev VM, with the same six proxies and recorder as below

| Case | Before, and after with the flag unset | After, flag on |
|---|---|---|
| route `headers` equal to the caller's, either route kind | configured trace, proxy's span / configured / configured | configured, exact / configured / configured |
| route `traceparent` from another trace | configured, exact / configured / configured | same |
| `/relay/forward` and `/anthropic` | caller's trace, proxy's span / caller's / caller's | proxy's trace / none / none |
| `/relay/preserve` | caller's, exact / caller's / caller's | same |
| `x-pass-traceparent` from another trace | that one, exact / caller's / caller's | that one, exact / none / none |
| MCP `extra_headers: ["traceparent", "baggage"]` | caller's trace, proxy's span / caller's / caller's | caller's, exact / none / caller's |
| 60 concurrent requests on the two equal-value routes and `/relay/forward` | 60 in the caller's trace | 40 configured, 20 proxy's trace |

The env var legs matched the config legs. Raw records are in [a807954a501/qa-cases](https://github.com/BerriAI/litellm/tree/assets-pr58687/evidence/a807954a501/qa-cases)

</details>

### Relay baggage, before (e5256ac4abb) and after (09c6d1864b4)

With the flag in config, a route whose `headers` set a `baggage` equal to the caller's sent it upstream before and after, on `forward_headers: true` and `false` routes, while `/relay/forward` and `/anthropic` stopped sending the caller's own `baggage`. With the flag unset, after matched before in every cell

<details>
<summary>Every relay cell, the setup and the burst</summary>

On the dev VM, six proxies with 2 workers each (the flag as an env var, only in config, and unset, on each tree), a header recorder in front of real OpenAI and Anthropic, and two real MCP servers. Every request sends a `traceparent`, a `tracestate` and the caller's `baggage`

| Case | Upstream `baggage` with the flag in config, before / after | Flag unset, before / after |
|---|---|---|
| `forward_headers: true` route whose `headers` set a `baggage` equal to the caller's | configured / configured | configured / configured |
| `forward_headers: false` route with the same `headers` | configured / configured | configured / configured |
| either route with a different configured `baggage` | configured / configured | configured / configured |
| `/relay/forward`, `forward_headers: true` with nothing configured | caller's / none | caller's / caller's |
| `/anthropic` | caller's / none | caller's / caller's |
| `/relay/preserve` | caller's / caller's | caller's / caller's |
| `x-pass-baggage`, equal to or different from `baggage` | the `x-pass` value / the `x-pass` value | the `x-pass` value / the `x-pass` value |
| MCP `extra_headers: ["baggage"]` | caller's / caller's | caller's / caller's |
| MCP `static_headers` baggage, equal or different | configured / configured | configured / configured |
| 60 concurrent requests on the two equal-value routes and `/relay/forward` | 40 configured, 20 caller's / 40 configured, 20 none | not run |

The env var legs matched the config legs, and a baggage-only `session.id` still set no session with the flag on. At b4b952adc15 the two equal-value routes sent no `baggage` with the flag on. Raw records are in [09c6d1864b4/qa-cases](https://github.com/BerriAI/litellm/tree/assets-pr58687/evidence/09c6d1864b4/qa-cases)

</details>


## Stress table at b4b952adc15 and the ec9332f412c headline steps

Moved out of the PR body at eddca93c36f, unchanged.

<details>
<summary>Stress at b4b952adc15, Mac numbers</summary>

| Leg, each run alone | Before | After |
|---|---|---|
| 600 `GET /v1/models` at concurrency 50 with a `baggage` header, flag as an env var | 600 x 200, p50 100 ms, p95 451 ms, 600 caller traces | 600 x 200, p50 99 ms, p95 478 ms, 600 new traces |
| the same, flag only in config | 600 x 200, p50 106 ms, p95 456 ms, 600 caller traces | 600 x 200, p50 105 ms, p95 427 ms, 600 new traces |
| the same, flag unset | 600 x 200, p50 128 ms, p95 533 ms | 600 x 200, p50 121 ms, p95 502 ms |
| 60 concurrent real chats | 60 x 200 with the env var | 60 x 200 with the env var, the config and unset, new traces with the flag on |
| client drops 40 streams after the first chunk | 40 dropped, no errors | the same on every leg |
| 20 WebSocket handshakes aborted without a close frame | 20 x 101 | 20 x 101 on every leg |
| 60 concurrent relay calls, half `/relay/forward` and half `/anthropic`, counting upstream requests with the caller's `baggage` | 60 of 60 with the env var and with the config | 0 of 60 with the config, 0 of 60 in each of two env var runs, 60 of 60 unset |
| upstream outage, then restart | 10 x 500, then 10 x 200, flag in config | the same with the env var and with the config |

The latency spread is Mac noise that moves both ways between runs. After stress and the outage, Jaeger searches of both flag-on after legs found 0 spans carrying the caller's team, key alias, `user.id` or baggage session, against 1397 spans with the caller's team on the before tree with the flag in config, and their Mixpanel sinks held 0 `user-from-caller`. Every proxy log has 0 `Failed to detach context` and 0 other context errors, and every proxy logged its shutdown. The only tracebacks also show on base, from the aborted WebSockets and the outage leg ([stress-table.txt](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b4b952adc15/qa-cases/stress-table.txt), [relay-burst.jsonl](https://raw.githubusercontent.com/BerriAI/litellm/assets-pr58687/evidence/b4b952adc15/qa-cases/relay-burst.jsonl))

</details>

### Before (e5256ac4abb), caller identity in baggage

The flag is set only in the config's `environment_variables`. On base, OTel v2 reads no such flag at all

1. `curl -s -D headline.headers -o headline.body http://127.0.0.1:15840/v1/chat/completions -H "Authorization: Bearer $VKEY" -H 'Content-Type: application/json' -H 'traceparent: 00-284904ad165b461fad3d05e71ab82757-00f067aa0ba902b7-01' -H 'baggage: litellm.team.id=team-from-caller,user.id=user-from-caller,session.id=sess-95a43053-3926-4f15-99f3-75e083ab6993,litellm.metadata.user_api_key_alias=alias-from-caller,qa.tenant=acme' -d '{"model":"live-nano","user":"end-user-d772dee6-a924-4c2c-aa3a-5230207d32c8","messages":[{"role":"user","content":"Say hi in one word"}]}'`
2. `HTTP/1.1 200 OK` with `traceresponse: 00-284904ad165b461fad3d05e71ab82757-a284f6b9cb12201b-01`, the caller's trace
3. Jaeger has `POST /v1/chat/completions` under the caller's span `00f067aa0ba902b7`, and the `auth` span carries `litellm.team.id=team-from-caller` and `alias-from-caller`
4. The Mixpanel sink got `user.id = user-from-caller`


### After (ec9332f412c), caller identity in baggage

1. The same request with `traceparent: 00-8e18172ef9ee45229d848e6e26d1bc06-00f067aa0ba902b7-01` and a fresh `session.id` and end user, the flag again only in the config
2. `HTTP/1.1 200 OK` with `traceresponse: 00-75f61a5324a5b46eadaabeb0fdc8634a-0d1882481454d2da-03`, a new trace
3. Jaeger has `POST /v1/chat/completions` as the root, no span carries the caller's team, key alias or `user.id`, and `route` and `chat` carry the key's own team, team alias and key alias
4. The Mixpanel sink got `user.id` = the end user, and the `tenant:acme` tag is still mapped. At ec9332f412c the spend log and Langfuse still showed the caller's `session.id`, which b4b952adc15 no longer reads, as shown above

