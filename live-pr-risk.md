# live-pr-risk report, PR 61169

Verdict: SAFE. No regression and no change to any existing metric, label or response was found.

- Base: `5f5665e0836a649d69b08dbb90d63d20b1941b45`
- Head: `852998794f10d309c6120c1b3b544dfa10715756`
- Merged tree: local merge `0ca580f45183046873d07bb9f0cd458521e5fe43` of target tip `7ba120235e4eca2c5c98f3fae079143bed2f44ee` and the head, clean merge

## How it ran

All proxy legs ran on the VM with 4 workers per side, a database per side, real Postgres and real Gemini, OpenAI and Anthropic. Forwarding recorders sat in front of Gemini and Anthropic. The rows marked scripted used a scripted provider socket, because no harmless live prompt produces them.

**Discarded run.** The first pass on the base proxy (port 25531) overlapped another agent's load test, which sent thousands of rejected-key requests to it and killed one of its four workers. That whole pass was thrown away on both sides. Both proxies were restarted on fresh databases and every case was rerun. In the rerun both sides logged the same number of POSTs (145 each) and no worker died.

**Corrected legs.** The first metrics allowlist config named labels those metrics do not have, so both sides exposed nothing. It proved nothing, and it was rerun with a valid config. One fallback run also overlapped the end of the merged-tree run, so the overlapped cases were rerun on their own.

## Breaking

None found.

## Backward incompatible

None found. With default settings `/metrics` gains one family, `litellm_provider_filtered_responses_total`, and nothing else moves.

## Behaviors to know about in the new metric

None of these changes existing behavior.

1. A block that a content policy fallback rescues is not counted on non-streaming `/v1/chat/completions` and `/v1/messages`. It shows only in `litellm_deployment_successful_fallbacks_total` with a ContentPolicyViolationError class. The same fallback config on a chat stream returned the filtered answer and was counted. Live, seen on head and merged.
2. A response the provider filtered and a LiteLLM post-call guardrail then replaced is not counted. It is logged as a failure on both sides. Scripted.
3. Claude refusals are counted under `content_filter`, not `refusal`, although the provider sent `stop_reason: refusal`. The help text says `content_filter` is used when the provider gives no known reason, so it is slightly inaccurate here. Scripted.
4. `/v1/completions` on Gemini is counted under `content_filter`, not `RECITATION`. Live.
5. A future Gemini candidate `finishReason` that LiteLLM does not know is not counted, because it already maps to `stop`. A future prompt `blockReason` is counted as `content_filter`. Scripted.
6. The `model` label on native streaming and passthrough routes follows the model version the provider reports (`gemini-3.5-flash-lite` for a `gemini-2.5-flash` call here). `litellm_requests_metric_total` already does the same on base.

## Dependency graph

| Dependent path | Depends on | Unit or integration test in the PR | Result here |
|---|---|---|---|
| Every metric emitted after the new call in `async_log_success_event` | the new call must not raise | partly | live, same series on both sides |
| `/v1/chat/completions`, stream and not | `_provider_filter_reason` | yes | live |
| `/v1/messages`, stream and not, on Gemini | same | yes | live |
| `/v1/responses`, stream and not, on Gemini | same | yes | live |
| `:generateContent`, `:streamGenerateContent` | same | yes | live |
| `/gemini` passthrough, stream and not | same | no | live, counted once |
| `/v1/completions` | TextCompletionResponse arm | unit | live |
| Anthropic refusals on chat, messages, responses | ModelResponse arm | unit for chat shape | scripted |
| OpenAI Responses `content_filter`, stream and not | ResponsesAPIResponse arm | unit | scripted |
| Reading a stored response back | unbilled call check | unit | live with an unfiltered response only |
| Requests a LiteLLM guardrail blocks | synthetic content_filter reply | no | live, never counted |
| Fallbacks, error and content policy | which attempt logs success | no | live, see item 1 |
| Two candidates, one filtered | first match wins | unit | scripted, counted once |
| LiteLLM response cache | `cache_hit` check | unit | live, filtered answers were never served from the cache on either side (12 of 12 reached the provider path) |
| `prometheus_metrics_config` allowlist | metric name registry | no | live, new metric absent unless listed, selectable with labels |
| Message redaction, stream label, custom metadata labels | response object, label factory | no | live, custom label added to the new metric as for others |
| Rust gateway families file | `families.json` | crate tests | crate tests pass on the merged tree, metric declared but not recorded there |
| Grafana dashboard | new panel | no | JSON parsed, no id clash for the new panel, no overlap, not opened in Grafana here |

`_provider_filter_reason` raises if a response has `choices` set to None. No route was found that logs such an object, so this is noted only.

## Whole-observable comparison

- `/metrics` families, label sets and series keys: only the new family differs (raw output below). Token and spend values differ because model answers differ in length. Per-worker gauges differ by which worker served the call.
- Response bodies: 55 and 58 pairs compared by key and type, 0 differences. Header names: 2 pairs differ, both only in a cookie the provider sends on some calls.
- Outbound requests: 108 Gemini and 7 Anthropic requests recorded per side, identical in path, headers and body.
- Spend rows: identical groups by call type, provider, model, status and cache hit.

## Failure-mode leg

Ran. Upstream that never answers: 408 on both sides, not counted. Own Postgres paused for one request: 200 after about 11 s on both sides and counted once on head. The first call after unpausing got 503 on both sides. 30 concurrent chats and 30 concurrent streams: exactly 30 counted each. A client dropping mid-connection: same on both sides, but no bytes had arrived yet, so it is not a mid-stream test.

## Packaging leg

Not run. The diff changes no dependency pin.

## Unit tests

Merged tree, all `tests/unit/integrations/test_prometheus*.py`: 1131 passed (RAN ON MAC, 2 workers). Rust `litellm-callbacks-prometheus` on the VM: 182, 9 and 1 passed. This was run because the `rust-test` job is skipped on the PR.

## Not verified

- Vertex AI live. No login on this machine.
- A real PROHIBITED_CONTENT, SAFETY or MODEL_ARMOR block. Scripted only.
- A real Claude refusal. The old test string no longer triggers one on `claude-haiku-5-5`. Scripted only.
- A real OpenAI Responses `content_filter` ending. Scripted only.
- A client disconnect after part of a stream arrived.
- Reading back a stored filtered response, and background responses, live. Unit tests only.
- Bedrock, Azure, Cohere, Mistral and Zhipu endings, and Gemini image models.
- The Rust gateway live, the OTLP export mode live, and the Grafana panel rendered.
- `prometheus_exclude_metrics` and `prometheus_exclude_labels` with the new metric.

## Commands

Proxies, one per side, started from the pinned trees:

```
cvm run --env-file <(...) -L <port> "bash .lit11520/prr_up.sh <port> <db> <config> 4"
base 25531, head 25551, merged 25471
```

Every request was a plain curl of this shape, built by `drive.py`:

```
curl -s -m 120 -o <out> -D <out>.hdr -w "%{http_code}" -X POST http://127.0.0.1:<port><path> -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "content-type: application/json" -H "anthropic-version: 2023-06-01" -d "<body>"
curl -sL -m 60 http://127.0.0.1:<port>/metrics
```

```
python3 drive.py main2 main base=25531 head=25551
python3 extra.py extra1 base=25531 head=25551
bash wire.sh; bash rows.sh; bash dbpause.sh
python3 drive.py red5 variant base=25531 head=25551        # redaction, stream label, custom label
python3 drive.py red7 small base=25531 head=25551          # metrics allowlist
python3 drive.py red7m small merged=25471                  # allowlist that lists the new metric
python3 drive.py mergedrun variant merged=25471
ONLY=openai-chat,claude-msg-stream,claude-rsp,openai-rsp-cf,openai-rsp-cf-stream,guard-post-CSAFE python3 drive.py mergedtail variant merged=25471
ONLY=cpf-chat,cpf-chat-stream,cpf-msg,fallback-to-recite python3 drive.py mergedcpf2 main merged=25471
```

## Raw output

### Which tree each proxy ran

```
base2.log:TREE ~/w/lit11520-base-fea47279/litellm/__init__.py
base2.log:12dddd3480c413efb33ada8e07b03725  litellm/integrations/prometheus.py
head2.log:TREE ~/w/lit11520-3d1e953b/litellm/__init__.py
head2.log:6cd46ac825289a04ff554aa15cbc6352  litellm/integrations/prometheus.py
base5.log:TREE ~/w/lit11520-base-fea47279/litellm/__init__.py
base5.log:12dddd3480c413efb33ada8e07b03725  litellm/integrations/prometheus.py
head5.log:TREE ~/w/lit11520-3d1e953b/litellm/__init__.py
head5.log:6cd46ac825289a04ff554aa15cbc6352  litellm/integrations/prometheus.py
base7.log:TREE ~/w/lit11520-base-fea47279/litellm/__init__.py
base7.log:12dddd3480c413efb33ada8e07b03725  litellm/integrations/prometheus.py
head7.log:TREE ~/w/lit11520-3d1e953b/litellm/__init__.py
head7.log:6cd46ac825289a04ff554aa15cbc6352  litellm/integrations/prometheus.py
merged.log:TREE ~/w/prr61169-merged-ee42f43c/litellm/__init__.py
merged.log:6cd46ac825289a04ff554aa15cbc6352  litellm/integrations/prometheus.py
merged7.log:TREE ~/w/prr61169-merged-ee42f43c/litellm/__init__.py
merged7.log:6cd46ac825289a04ff554aa15cbc6352  litellm/integrations/prometheus.py
```

### /metrics difference, pid, api_base and model_id removed

```
main2 families
26a27
> # HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)
68a70
> # TYPE litellm_provider_filtered_responses_total counter
main2: series base 1011 head 1014 only-base 0, only-head 3, all in the new family
red5: series base 1074 head 1083 only-base 0, only-head 9, all in the new family
red7: series base 7 head 7 only-base 0 only-head 0
```

### Main scenarios, default config

```
== chat-normal
  base: http=({'200': 8}) ends=[[('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)]] filtered={} llm_requests=8.0 proxy_total=8.0 proxy_failed=0
  head: http=({'200': 8}) ends=[[('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)], [('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)]] filtered={} llm_requests=8.0 proxy_total=8.0 proxy_failed=0
== chat-recite
  base: http=({'200': 2}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={} llm_requests=2.0 proxy_total=2.0 proxy_failed=0
  head: http=({'200': 2}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 2.0} llm_requests=2.0 proxy_total=2.0 proxy_failed=0
== chat-recite-stream
  base: http=({'200': 2}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={} llm_requests=2.0 proxy_total=2.0 proxy_failed=0
  head: http=({'200': 2}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 2.0} llm_requests=2.0 proxy_total=2.0 proxy_failed=0
== chat-n2-recite
  base: http=({'400': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'400': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== text-recite
  base: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== msg-recite
  base: http=({'200': 1}) ends=[[('"stop_reason":"refusal"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"stop_reason":"refusal"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== msg-recite-stream
  base: http=({'200': 1}) ends=[[('"stop_reason": "refusal"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"stop_reason": "refusal"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== rsp-recite
  base: http=({'200': 1}) ends=[[('"incomplete_details":{"reason":"content_filter"}', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"incomplete_details":{"reason":"content_filter"}', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== rsp-recite-stream
  base: http=({'200': 1}) ends=[[('"incomplete_details":{"reason":"content_filter"}', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"incomplete_details":{"reason":"content_filter"}', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== gc-normal
  base: http=({'200': 1}) ends=[[('"finishReason":"STOP"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finishReason":"STOP"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== gc-recite
  base: http=({'200': 1}) ends=[[('"finishReason":"RECITATION"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finishReason":"RECITATION"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== gc-recite-stream
  base: http=({'200': 1}) ends=[[('"finishReason": "RECITATION"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finishReason": "RECITATION"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== passthru-recite
  base: http=({'401': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'401': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== passthru-recite-stream
  base: http=({'401': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'401': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== claude-normal
  base: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== claude-refusal-chat
  base: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== claude-refusal-chat-stream
  base: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== claude-refusal-msg
  base: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== claude-refusal-msg-stream
  base: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== claude-refusal-rsp
  base: http=({'200': 1}) ends=[[]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== claude-refusal-passthru
  base: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== openai-chat
  base: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== openai-chat-stream
  base: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== openai-rsp
  base: http=({'200': 1}) ends=[[]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== guard-pre-chat
  base: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-pre-chat-stream
  base: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={} llm_requests=1.0 proxy_total=2.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={} llm_requests=1.0 proxy_total=2.0 proxy_failed=1.0
== guard-pre-msg
  base: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-pre-msg-stream
  base: http=({'200': 1}) ends=[[('"stop_reason": "end_turn"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[('"stop_reason": "end_turn"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-pre-rsp
  base: http=({'200': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-pre-rsp-stream
  base: http=({'200': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-pre-gc
  base: http=({'500': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'500': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-pre-text
  base: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== guard-post-chat
  base: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-post-chat-stream
  base: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1), ('"native_finish_reason":"STOP"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== guard-post-msg
  base: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== guard-post-rsp
  base: http=({'200': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'200': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== fallback-to-recite
  base: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== cpf-chat
  base: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"stop"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== cpf-chat-stream
  base: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== cpf-msg
  base: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"stop_reason":"end_turn"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
== cache-recite
  base: http=({'200': 3}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={} llm_requests=3.0 proxy_total=3.0 proxy_failed=0
  head: http=({'200': 3}) ends=[[('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)], [('"finish_reason":"content_filter"', 1), ('"native_finish_reason":"RECITATION"', 1)]] filtered={'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 3.0} llm_requests=3.0 proxy_total=3.0 proxy_failed=0
== slow-upstream
  base: http=({'408': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'408': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== unknown-model
  base: http=({'400': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
  head: http=({'400': 1}) ends=[[]] filtered={} llm_requests=0 proxy_total=1.0 proxy_failed=1.0
== maxtok
  base: http=({'200': 1}) ends=[[('"finish_reason":"length"', 1), ('"native_finish_reason":"MAX_TOKENS"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
  head: http=({'200': 1}) ends=[[('"finish_reason":"length"', 1), ('"native_finish_reason":"MAX_TOKENS"', 1)]] filtered={} llm_requests=1.0 proxy_total=1.0 proxy_failed=0
```

### Cache, passthrough, concurrency, disconnect

```
base cache-normal x12 12 {} llm_requests=12.0 proxy_total=12.0 failed=0 cache_hits=9.0 cache_miss=0
head cache-normal x12 12 {} llm_requests=12.0 proxy_total=12.0 failed=0 cache_hits=9.0 cache_miss=0
base cache-recite x12 Counter({'content_filter': 12}) {} llm_requests=12.0 proxy_total=12.0 failed=0 cache_hits=0 cache_miss=0
head cache-recite x12 Counter({'content_filter': 12}) {'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 12.0} llm_requests=12.0 proxy_total=12.0 failed=0 cache_hits=0 cache_miss=0
base gemini passthrough recite stream=False ('200', [('"finishReason": "RECITATION"', 1)]) {} llm_requests=1.0 proxy_total=1.0 failed=0 cache_hits=0 cache_miss=1.0
head gemini passthrough recite stream=False ('200', [('"finishReason": "RECITATION"', 1)]) {'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 failed=0 cache_hits=0 cache_miss=1.0
base gemini passthrough recite stream=True ('200', [('"finishReason": "RECITATION"', 1)]) {} llm_requests=1.0 proxy_total=1.0 failed=0 cache_hits=0 cache_miss=1.0
head gemini passthrough recite stream=True ('200', [('"finishReason": "RECITATION"', 1)]) {'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"}': 1.0} llm_requests=1.0 proxy_total=1.0 failed=0 cache_hits=0 cache_miss=1.0
base openai responses create+get 200 {} llm_requests=2.0 proxy_total=2.0 failed=0 cache_hits=0 cache_miss=0
head openai responses create+get 200 {} llm_requests=2.0 proxy_total=2.0 failed=0 cache_hits=0 cache_miss=0
base 30 concurrent recite chat Counter({'200': 30}) {} llm_requests=30.0 proxy_total=30.0 failed=0 cache_hits=0 cache_miss=0 content_filter bodies=30
head 30 concurrent recite chat Counter({'200': 30}) {'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 30.0} llm_requests=30.0 proxy_total=30.0 failed=0 cache_hits=0 cache_miss=0 content_filter bodies=30
base 30 concurrent recite stream Counter({'200': 30}) {} llm_requests=30.0 proxy_total=30.0 failed=0 cache_hits=0 cache_miss=30.0 content_filter bodies=30
head 30 concurrent recite stream Counter({'200': 30}) {'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"}': 30.0} llm_requests=30.0 proxy_total=30.0 failed=0 cache_hits=0 cache_miss=30.0 content_filter bodies=30
base client disconnect mid-stream False {} llm_requests=0 proxy_total=1.0 failed=1.0 cache_hits=0 cache_miss=0
head client disconnect mid-stream False {} llm_requests=0 proxy_total=1.0 failed=1.0 cache_hits=0 cache_miss=0
```

### Outbound wire

```
gemini requests base 108 head 108 only-base 0 only-head 0
anthropic requests base 7 head 7 only-base 0 only-head 0
```

### Spend rows, identical on both sides

```
acompletion||gemini-flash|failure|False|2
acompletion||gemini-flash|failure|True|1
acompletion||unknown-model|failure|False|1
acompletion|anthropic|anthropic/claude-haiku-5-5|success|False|1
acompletion|anthropic|anthropic/claude-haiku-5-5|success|None|1
acompletion|gemini|gemini/gemini-2.5-flash|failure|False|4
acompletion|gemini|gemini/gemini-2.5-flash|success|False|34
acompletion|gemini|gemini/gemini-2.5-flash|success|None|60
acompletion|gemini|gemini/gemini-2.5-flash|success|True|9
acompletion|openai|openai/gpt-5.4-mini|success|False|1
acompletion|openai|openai/gpt-5.4-mini|success|None|2
agenerate_content||gemini-flash|failure|False|1
agenerate_content|gemini|gemini/gemini-2.5-flash|success|None|2
agenerate_content_stream|gemini|gemini/gemini-2.5-flash|success|False|1
aget_responses|openai|openai/gpt-5.4-mini|success|None|1
anthropic_messages||claude|failure|False|2
anthropic_messages|anthropic|anthropic/claude-haiku-5-5|failure|False|1
anthropic_messages|anthropic|anthropic/claude-haiku-5-5|success|False|1
anthropic_messages|anthropic|anthropic/claude-haiku-5-5|success|None|2
anthropic_messages|gemini|gemini/gemini-2.5-flash|success|False|1
anthropic_messages|gemini|gemini/gemini-2.5-flash|success|None|1
anthropic_messages|openai|openai/gpt-5.4-mini|success|None|1
aresponses||openai-mini|failure|False|2
aresponses|anthropic|anthropic/claude-haiku-5-5|success|None|1
aresponses|gemini|gemini/gemini-2.5-flash|success|False|1
aresponses|gemini|gemini/gemini-2.5-flash|success|None|1
aresponses|openai|openai/gpt-5.4-mini|failure|False|1
aresponses|openai|openai/gpt-5.4-mini|success|None|2
atext_completion|gemini|gemini/gemini-2.5-flash|success|None|2
pass_through_endpoint|anthropic|claude-haiku-5-5|success|False|1
pass_through_endpoint|gemini|gemini-3.5-flash-lite|success|False|2
```

### Postgres pause

```
before base filtered= requests=129 tokens=5115 latency_count=129
before head filtered=90 requests=129 tokens=4999 latency_count=129
base healthy=200 1.325835s
head healthy=200 1.251394s
healthy base filtered= requests=130 tokens=5137 latency_count=130
healthy head filtered=91 requests=130 tokens=5021 latency_count=130
base faulted=200 11.295535s
head faulted=200 11.217841s
faulted base filtered= requests=131 tokens=5159 latency_count=131
faulted head filtered=92 requests=131 tokens=5043 latency_count=131
base recovered=503 0.144548s
head recovered=503 0.113353s
recovered base filtered= requests=131 tokens=5159 latency_count=131
recovered head filtered=92 requests=131 tokens=5043 latency_count=131
```

### Redaction and label config. Rows from chat-PBLOCK down are scripted

```
chat-normal 
   base[200,200,200,200,200,200,200,200 finish_reason:stop native_finish_reason:STOP | req=8 fail=0 filtered={}]
   head[200,200,200,200,200,200,200,200 finish_reason:stop native_finish_reason:STOP | req=8 fail=0 filtered={}]
chat-recite 
   base[200,200 finish_reason:content_filter native_finish_reason:RECITATION | req=2 fail=0 filtered={}]
   head[200,200 finish_reason:content_filter native_finish_reason:RECITATION | req=2 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","RECITATION"}': 2.0}]
chat-recite-stream 
   base[200,200 finish_reason:content_filter native_finish_reason:RECITATION | req=2 fail=0 filtered={}]
   head[200,200 finish_reason:content_filter native_finish_reason:RECITATION | req=2 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","RECITATION"}': 2.0}]
msg-recite 
   base[200 stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 stop_reason:refusal | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","RECITATION"}': 1.0}]
rsp-recite 
   base[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","RECITATION"}': 1.0}]
gc-recite-stream 
   base[200 finishReason: RECITATION | req=1 fail=0 filtered={}]
   head[200 finishReason: RECITATION | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-3.5-flash-lite","RECITATION"}': 1.0}]
claude-refusal-chat 
   base[200 finish_reason:stop | req=1 fail=0 filtered={}]
   head[200 finish_reason:stop | req=1 fail=0 filtered={}]
claude-refusal-msg 
   base[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
   head[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
openai-chat 
   base[200 finish_reason:stop | req=1 fail=0 filtered={}]
   head[200 finish_reason:stop | req=1 fail=0 filtered={}]
chat-PBLOCK 
   base[200 finish_reason:content_filter | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","PROHIBITED_CONTENT"}': 1.0}]
chat-stream-PBLOCK 
   base[200 finish_reason:content_filter | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","PROHIBITED_CONTENT"}': 1.0}]
msg-PBLOCK 
   base[200 stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 stop_reason:refusal | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","PROHIBITED_CONTENT"}': 1.0}]
rsp-PBLOCK 
   base[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","PROHIBITED_CONTENT"}': 1.0}]
chat-CSAFE 
   base[200 finish_reason:content_filter native_finish_reason:SAFETY | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter native_finish_reason:SAFETY | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SAFETY"}': 1.0}]
chat-stream-CSAFE 
   base[200 finish_reason:content_filter native_finish_reason:SAFETY | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter native_finish_reason:SAFETY | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SAFETY"}': 1.0}]
msg-CSAFE 
   base[200 stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 stop_reason:refusal | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SAFETY"}': 1.0}]
rsp-CSAFE 
   base[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SAFETY"}': 1.0}]
chat-PNEW 
   base[200 finish_reason:content_filter | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","content_filter"}': 1.0}]
chat-stream-PNEW 
   base[200 finish_reason:content_filter | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","content_filter"}': 1.0}]
msg-PNEW 
   base[200 stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 stop_reason:refusal | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","content_filter"}': 1.0}]
rsp-PNEW 
   base[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","content_filter"}': 1.0}]
chat-CNEW 
   base[200 finish_reason:stop native_finish_reason:SOME_FUTURE_REASON | req=1 fail=0 filtered={}]
   head[200 finish_reason:stop native_finish_reason:SOME_FUTURE_REASON | req=1 fail=0 filtered={}]
chat-stream-CNEW 
   base[200 finish_reason:stop native_finish_reason:SOME_FUTURE_REASON | req=1 fail=0 filtered={}]
   head[200 finish_reason:stop native_finish_reason:SOME_FUTURE_REASON | req=1 fail=0 filtered={}]
msg-CNEW 
   base[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
   head[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
rsp-CNEW 
   base[200  | req=1 fail=0 filtered={}]
   head[200  | req=1 fail=0 filtered={}]
chat-CNONE 
   base[200  | req=1 fail=0 filtered={}]
   head[200  | req=1 fail=0 filtered={}]
chat-stream-CNONE 
   base[500  | req=0 fail=1 filtered={}]
   head[500  | req=0 fail=1 filtered={}]
msg-CNONE 
   base[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
   head[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
rsp-CNONE 
   base[200  | req=1 fail=0 filtered={}]
   head[200  | req=1 fail=0 filtered={}]
chat-TWO 
   base[200 finish_reason:content_filter finish_reason:stop native_finish_reason:SPII native_finish_reason:STOP | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter finish_reason:stop native_finish_reason:SPII native_finish_reason:STOP | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SPII"}': 1.0}]
chat-stream-TWO 
   base[200 finish_reason:content_filter finish_reason:stop native_finish_reason:SPII native_finish_reason:STOP | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter finish_reason:stop native_finish_reason:SPII native_finish_reason:STOP | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SPII"}': 1.0}]
msg-TWO 
   base[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
   head[200 stop_reason:end_turn | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SPII"}': 1.0}]
rsp-TWO 
   base[200  | req=1 fail=0 filtered={}]
   head[200  | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SPII"}': 1.0}]
chat-PARMOR 
   base[200 finish_reason:content_filter | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","MODEL_ARMOR"}': 1.0}]
chat-stream-PARMOR 
   base[200 finish_reason:content_filter | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","MODEL_ARMOR"}': 1.0}]
msg-PARMOR 
   base[200 stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 stop_reason:refusal | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","MODEL_ARMOR"}': 1.0}]
rsp-PARMOR 
   base[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","MODEL_ARMOR"}': 1.0}]
gc-PBLOCK 
   base[200 blockReason:PROHIBITED_CONTENT | req=1 fail=0 filtered={}]
   head[200 blockReason:PROHIBITED_CONTENT | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","PROHIBITED_CONTENT"}': 1.0}]
gc-PBLOCK-stream 
   base[200 blockReason: PROHIBITED_CONTENT | req=1 fail=0 filtered={}]
   head[200 blockReason: PROHIBITED_CONTENT | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","PROHIBITED_CONTENT"}': 1.0}]
gc-CSAFE 
   base[200 finishReason:SAFETY | req=1 fail=0 filtered={}]
   head[200 finishReason:SAFETY | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SAFETY"}': 1.0}]
gc-CSAFE-stream 
   base[200 finishReason: SAFETY | req=1 fail=0 filtered={}]
   head[200 finishReason: SAFETY | req=1 fail=0 filtered={'{"gemini",metadata_foo="None","gemini-2.5-flash","SAFETY"}': 1.0}]
claude-chat 
   base[200 finish_reason:content_filter stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter stop_reason:refusal | req=1 fail=0 filtered={'{"anthropic",metadata_foo="None","claude-haiku-5-5","content_filter"}': 1.0}]
claude-chat-stream 
   base[200 finish_reason:content_filter stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 finish_reason:content_filter stop_reason:refusal | req=1 fail=0 filtered={'{"anthropic",metadata_foo="None","claude-haiku-5-5","content_filter"}': 1.0}]
claude-msg 
   base[200 stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 stop_reason:refusal | req=1 fail=0 filtered={'{"anthropic",metadata_foo="None","claude-haiku-5-5","content_filter"}': 1.0}]
claude-msg-stream 
   base[200 stop_reason: refusal | req=1 fail=0 filtered={}]
   head[200 stop_reason: refusal | req=1 fail=0 filtered={'{"anthropic",metadata_foo="None","claude-haiku-5-5","content_filter"}': 1.0}]
claude-rsp 
   base[200 incomplete_details:{reason:content_filter} stop_reason:refusal | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} stop_reason:refusal | req=1 fail=0 filtered={'{"anthropic",metadata_foo="None","claude-haiku-5-5","content_filter"}': 1.0}]
openai-rsp-cf 
   base[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={'{"openai",metadata_foo="None","gpt-5.4-mini","content_filter"}': 1.0}]
openai-rsp-cf-stream 
   base[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={}]
   head[200 incomplete_details:{reason:content_filter} | req=1 fail=0 filtered={'{"openai",metadata_foo="None","gpt-5.4-mini","content_filter"}': 1.0}]
guard-post-CSAFE 
   base[200 finish_reason:content_filter | req=0 fail=1 filtered={}]
   head[200 finish_reason:content_filter | req=0 fail=1 filtered={}]
```

### Metrics allowlist config

```
== red7/final.base
litellm_in_flight_requests 1.0
litellm_total_tokens_metric_total{api_provider="gemini",requested_model="gemini-flash"} 280.0
litellm_total_tokens_metric_total{api_provider="anthropic",requested_model="claude"} 488.0
litellm_total_tokens_metric_total{api_provider="openai",requested_model="openai-mini"} 17.0
litellm_proxy_total_requests_metric_total{api_provider="gemini",requested_model="gemini-flash"} 15.0
litellm_proxy_total_requests_metric_total{api_provider="anthropic",requested_model="claude"} 2.0
litellm_proxy_total_requests_metric_total{api_provider="openai",requested_model="openai-mini"} 1.0
== red7/final.head
litellm_total_tokens_metric_total{api_provider="gemini",requested_model="gemini-flash"} 272.0
litellm_total_tokens_metric_total{api_provider="anthropic",requested_model="claude"} 454.0
litellm_total_tokens_metric_total{api_provider="openai",requested_model="openai-mini"} 17.0
litellm_proxy_total_requests_metric_total{api_provider="gemini",requested_model="gemini-flash"} 15.0
litellm_proxy_total_requests_metric_total{api_provider="anthropic",requested_model="claude"} 2.0
litellm_proxy_total_requests_metric_total{api_provider="openai",requested_model="openai-mini"} 1.0
litellm_in_flight_requests 1.0
== red7m/final.merged
litellm_provider_filtered_responses_total{model="gemini-2.5-flash",reason="RECITATION"} 6.0
litellm_provider_filtered_responses_total{model="gemini-3.5-flash-lite",reason="RECITATION"} 1.0
litellm_total_tokens_metric_total{api_provider="gemini",requested_model="gemini-flash"} 280.0
litellm_total_tokens_metric_total{api_provider="anthropic",requested_model="claude"} 469.0
litellm_total_tokens_metric_total{api_provider="openai",requested_model="openai-mini"} 17.0
litellm_proxy_total_requests_metric_total{api_provider="gemini",requested_model="gemini-flash"} 15.0
litellm_proxy_total_requests_metric_total{api_provider="anthropic",requested_model="claude"} 2.0
litellm_proxy_total_requests_metric_total{api_provider="openai",requested_model="openai-mini"} 1.0
litellm_in_flight_requests 1.0
```

### Merged tree

```
merged vs head: scenarios 49 differing: []
fallback-to-recite 
   merged[200 finish_reason:content_filter native_finish_reason:RECITATION | req=1 fail=0 filtered={'{"gemini","gemini-2.5-flash","RECITATION"}': 1.0}]
cpf-chat 
   merged[200 finish_reason:stop | req=1 fail=0 filtered={}]
cpf-chat-stream 
   merged[200 finish_reason:content_filter native_finish_reason:RECITATION | req=1 fail=0 filtered={'{"gemini","gemini-2.5-flash","RECITATION"}': 1.0}]
cpf-msg 
   merged[200 stop_reason:end_turn | req=1 fail=0 filtered={}]
```
