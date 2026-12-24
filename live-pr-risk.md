# live-pr-risk report, PR 61169

Verdict: SAFE at the tested head. No regression was found, and no existing metric, label, value or response changed.

- Base: `5f5665e0836a649d69b08dbb90d63d20b1941b45` (prometheus.py md5 `12dddd3480c413efb33ada8e07b03725`)
- Head: `afa4252eb45e02715233951bbea7be5186a318fd` (md5 `b690e4c32a78fffbbd3bc8c9f62b5128`). Every head result below is from this commit. Head runs made at 09b80a2d936 were stopped and thrown away.
- Previous head, used only to prove the rig can see the old bug: `852998794f10d309c6120c1b3b544dfa10715756`
- Merged tree: GitHub merge ref `00fbe8f1665e5b39f93498ed48525a088be14959`, parents target tip `0ab12dca6a7ce34279ff7a14f9de4d40af698cbf` and the head. The target moved past the pinned tip `1b8abee86c1e` while this ran.

## Breaking

None found.

## Backward incompatible

None found. `/metrics` gains one family. With all three of its labels excluded that family is a single unlabelled counter, which reads 0 before the first filtered response, as unlabelled counters do.

## The guarantee, checked

Every counter and histogram count recorded at the base was recorded at the head with the same value, in every case that used the scripted provider, in all eight valid legs. The only counters that differ are output tokens, total tokens and spend on live Gemini calls, because the model's answer length changes from call to call. Where the response body carries usage, the metric equals it on both sides (table below).

| Leg | Config | Workers | Cases | Counters differing on scripted cases | New series on head |
|---|---|---|---|---|---|
| def1 | default labels | 1 | 70 | 0 | 11 |
| def4 | default labels | 4 | 55 | 0 | 10 |
| all1 | excludes model, api_provider, reason | 1 | 45 | 0 | 1, unlabelled |
| all4 | excludes model, api_provider, reason | 4 | 55 | 0 | 1, unlabelled |
| mr1 | excludes model, reason | 1 | 45 | 0 | 5, by provider |
| ap1 | excludes api_provider | 1 | 45 | 0 | 10, by model and reason |
| cap2 | excludes all three, series cap of 3 | 2 | 45 | 0 | 1, unlabelled |
| red1 | message redaction, stream label, custom metadata label | 1 | 45 | 0 | 10, with the custom label |

At the previous head the all-excluded leg lost data. 475 counter values differed from the base, the scrape had 182 series keys against 249, and each filtered response logged `No label names were set when constructing counter:litellm_provider_filtered_responses`. The same leg at the new head has none of that.

A real logger was also run in process for 18 settings, among them all seven ways of excluding the three labels, the series cap, the series TTL, custom labels and tags, and an allowlist. In the 16 settings the base accepts, head and base had the same series with the same values, buckets, sums and gauges included. The other two settings name the new metric, so the base rejects them.

## Behaviors to know about

These are properties of the new metric, or were already there. None changes existing behavior.

1. A block that a content policy fallback rescues is not counted on non-streaming chat and messages. Only the response the caller got is counted, under the fallback model. A chat stream under the same config returns the filtered answer and is counted.
2. A response the provider filtered and a LiteLLM post-call guardrail then replaced is not counted. It is logged as a failure on both sides.
3. Claude refusals are counted as `content_filter`, not `refusal`. Gemini on `/v1/completions` and Bedrock `guardrail_intervened` are also counted as `content_filter`.
4. A future Gemini `blockReason` is counted as `content_filter`. A future candidate `finishReason` is not counted, because LiteLLM already maps it to `stop`.
5. On native Gemini streams the `model` label follows the version the provider reports. `litellm_requests_metric_total` does the same at the base.
6. Existing at the base and unchanged: if an operator's settings remove every label from `litellm_total_tokens_metric`, a request raises `No label names were set` and loses later metrics. Shown at base and head. By reading, `litellm_zero_cost_requests_total` has the same call shape. This PR's metric no longer has the problem.

## Dependency table

What changed is one new call in the middle of `async_log_success_event`, its helpers, a new constant built from the finish reason map, the metric name registry, the Rust families file and a dashboard panel.

| Dependent path | Depends on | Test in the PR | Result here |
|---|---|---|---|
| Every metric written after the new call | the call must not raise | unit, all labels excluded | live, 8 legs, same values |
| `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, stream and not | response shape reader | integration, for Gemini and Vertex | live with RECITATION, scripted for the rest |
| `:generateContent`, `:streamGenerateContent` | same | integration | live and scripted |
| `/gemini` passthrough, stream and not | same | none | live, counted once each |
| `/v1/completions` | text completion arm | unit | live and scripted |
| Claude, OpenAI chat and responses, Bedrock converse | same | unit, by shape | scripted |
| Embeddings, a response with no choices | same | none | scripted, not counted, no error |
| `prometheus_exclude_labels`, all subsets | label factory, empty label set | unit, all three | live for 3 subsets, in process for all 7 |
| `prometheus_metrics_max_series_per_metric` | `_LabeledMetric` wrapper | none | live and in process |
| `prometheus_exclude_metrics`, `prometheus_metrics_config` | metric name registry, no-op metric | none | in process |
| Custom metadata labels, tags, stream label, redaction | label factory, response object | none | live, tags in process |
| Reading a stored response back | unbilled call check | unit | live route, scripted provider: create counted once, 3 reads not counted |
| LiteLLM response cache | `cache_hit` check | unit | filtered answers were never served from the cache on either side, so the check itself ran only in the unit test |
| Guardrail blocks and content policy fallbacks | which attempt logs success | none | scripted, see items 1 and 2 |
| Rust families file | generated list | unit and crate tests | 182, 9 and 1 passed on the merged tree. That gateway declares the metric and does not record it |
| Grafana dashboard | new panel | none | parsed: one panel added, none removed or changed, no overlap, no new id clash. Not opened |

## Whole-observable comparison, default config

- `/metrics`: HELP and TYPE lines, label sets and series keys differ only by the new family.
- Gauges: budget, limit and count gauges are the same in the one-worker legs. Those that do differ are remaining budget, which follows live token spend, and the remaining and used rate limit gauges, which depend on where in the minute a call lands. In the 2 and 4 worker legs more gauges differ, because each worker holds its own copy. The in-process run compares gauges exactly and finds no difference.
- Response bodies: 136 pairs compared by shape, 1 difference. Gemini split one live stream into 2 text chunks on one side and 1 on the other. Header names: 0 differences.
- Outbound requests: 15 Gemini requests per side, identical. Scripted provider: identical apart from one extra `GET /v1/models`, a 10 minute poll that the longer running base proxy reached, and one request from the database pause leg.
- Spend rows: 26 groups on each side by call type, provider, model, status and cache hit. Two groups differ by one row, both from the database pause leg.

## Failure-mode leg

- Upstream that never answers: 408 on both sides, not counted.
- Own Postgres paused during a filtered request: 503 on both sides after 15 to 40 s, not counted. After the unpause one side kept answering 503 while the other answered 200. In two cycles the base was still answering 503 at the last of 6 polls, about 10 s later, and it was not timed further. In one cycle the head recovered on the fifth poll. In four cycles that was head, base, base, head, so it is not tied to the PR. It hit whichever side's paused call had failed earlier.
- 40 concurrent filtered requests: 40 counted, on 1 and on 4 workers, with labels and without.
- Client that leaves in the middle of a stream, before the filter reason arrived: logged as a normal success on both sides, not counted.

## Packaging leg

Not run. The diff moves no dependency pin.

## Discarded runs

The VM was short of memory and its `earlyoom` daemon was killing processes of every session, 502 in about an hour. It killed workers of these proxies on the base and on the head, which showed up as lost connections. Every run it touched was thrown away: the first 4-worker default pass, one series cap pass, one redaction pass and one merged-tree pass. They were rerun until no worker had been killed and no request had lost its connection. The two shared proxies also each lost 2 workers at some point. The live rows taken from them had no lost connection and matched on every counter.

## Unit tests

- Head, 5 Prometheus test files including the one in this PR: 236 passed (RAN ON MAC, 2 workers).
- Merged tree, all `test_prometheus*` files plus the internal call metadata tests: 1184 passed (RAN ON MAC, 2 workers).

## Not verified

- Vertex AI live. There is no working login on this machine. Vertex shares the Gemini parser.
- A real PROHIBITED_CONTENT, SAFETY, SPII or MODEL_ARMOR ending, a real Claude refusal, a real OpenAI content_filter ending and a real Bedrock guardrail ending. All scripted. RECITATION is the only live filter reason.
- Background responses, polled or streamed. Unit tests only.
- Azure, Cohere, Mistral, Zhipu and Gemini image model endings.
- The OTLP export mode of the metrics, the Rust gateway live, and the Grafana panel rendered.
- Excluding only model, only reason, model with api_provider, or api_provider with reason was checked in process, not on a live proxy. The series TTL was checked in process only.
- Changes to `litellm_logging.py` that reached the target branch after `0ab12dca6a7c`.
- The merged tree ran with the head's compiled Rust module, not one built from the merge.

## Commands

Proxies, one per side, from the pinned trees. Each had its own database in this run's own Postgres container.

```
cvm run --env-file <(...) -L <port> "bash .lit11520/r2_up.sh <port> <db> <config> <workers>"
```

Every request was a curl built by `drive.py`, followed by a scrape until the counters settled:

```
curl -s -m 120 -N -o <out> -D <out>.hdr -w "%{http_code}" http://127.0.0.1:<port><path> -H "content-type: application/json" -H "anthropic-version: 2023-06-01" -H "Authorization: Bearer $KEY" -d "<body>"
curl -sL -m 60 http://127.0.0.1:<port>/metrics
```

```
python3 drive.py def1 base 25561 main ; python3 drive.py def1 head 25562 main ; python3 cmp.py def1 base head ; python3 diffs.py def1
bash leg.sh all1 r2-all.yaml 1 excl a1 lit11520-prev:prev:25563 ; bash leg.sh all1 r2-all.yaml 1 excl a1 lit11520:head:25563
bash multi.sh all1:r2-all.yaml:1:excl:lit11520-base:base:25561 mr1:r2-mr.yaml:1:excl:lit11520-base:base:25562 mr1:r2-mr.yaml:1:excl:lit11520:head:25563
bash multi.sh ap1:r2-ap.yaml:1:excl:lit11520-base:base:25561 ap1:r2-ap.yaml:1:excl:lit11520:head:25562 cap1:r2-cap.yaml:1:excl:lit11520:head:25563   # the cap1 half was thrown away
bash valid.sh 3 red1:r2-red.yaml:1:excl:lit11520-base:base:25561 red1:r2-red.yaml:1:excl:lit11520:head:25562
bash valid.sh 3 cap2:r2-cap.yaml:2:excl:lit11520-base:base:25561 cap2:r2-cap.yaml:2:excl:lit11520:head:25562
bash valid.sh 3 def4:r2-def.yaml:4:mw:lit11520-base:base:25561 def4:r2-def.yaml:4:mw:lit11520:head:25562
bash valid.sh 3 merged1:r2-def.yaml:1:mw:risk2-61169-merged:head:25563
bash valid.sh 2 all4:r2-all.yaml:4:mw:lit11520-base:base:25561 all4:r2-all.yaml:4:mw:lit11520:head:25562
python3 run_matrix.py base,prev ; python3 run_matrix.py base,head
bash fail.sh ; bash fail2.sh
python -m pytest -q -n 2 --timeout=300 tests/unit/integrations/test_prometheus*.py tests/unit/enterprise/integrations/test_prometheus.py tests/unit/litellm_core_utils/test_internal_call_metadata.py
cargo test -j 12 -p litellm-callbacks-prometheus
```

## Raw output

### Which tree each proxy ran

```
d1_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
d1_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
a1_prev: ~/w/lit11520-prev-809a28b7/litellm/__init__.py 6cd46ac825289a04ff554aa15cbc6352
a1_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
all1_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
mr1_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
mr1_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
ap1_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
ap1_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
red1_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
red1_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
cap2_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
cap2_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
def4_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
def4_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
merged1_head: ~/w/risk2-61169-merged-0b8f4f65/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
all4_base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
all4_head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
risk-base: ~/w/lit11520-base-fea47279/litellm/__init__.py 12dddd3480c413efb33ada8e07b03725
risk-head: ~/w/lit11520-3d1e953b/litellm/__init__.py b690e4c32a78fffbbd3bc8c9f62b5128
```

### Base against head per leg: every counter that differs, then the scrape differences

Gauge lines are left out here and described above.

```
== def1
COUNTER real-ok litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 6.0 7.0
COUNTER real-ok litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="default",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 2.46e-05 2.71e-05
COUNTER real-ok litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 38.0 39.0
COUNTER real-rec-chat-st litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 37.0 44.0
COUNTER real-rec-chat-st litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 0.00010450000000000002 0.00012200000000000001
COUNTER real-rec-chat-st litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 77.0 84.0
COUNTER real-rec-msg-st litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 24.0 22.0
COUNTER real-rec-msg-st litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 6.6e-05 6.099999999999999e-05
COUNTER real-rec-msg-st litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 44.0 42.0
COUNTER real-rec-rsp-st litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 15.0 22.0
COUNTER real-rec-rsp-st litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 4.35e-05 6.099999999999999e-05
COUNTER real-rec-rsp-st litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 35.0 42.0
cases 70 counter/count deltas differing 12 gauge deltas differing 30 new-metric deltas 49
HELP/TYPE lines 96 98 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 463 474 only base [] only head ['litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="bedrock",model="converse/anthropic.claude-3-haiku-20240307-v1:0",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="MODEL_ARM
```
```
== def4
COUNTER real-ok litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 6.0 4.0
COUNTER real-ok litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="default",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 2.46e-05 1.9600000000000002e-05
COUNTER real-ok litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 38.0 36.0
COUNTER real-rec-chat-st litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 45.0 44.0
COUNTER real-rec-chat-st litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 0.00012450000000000002 0.00012200000000000004
COUNTER real-rec-chat-st litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 85.0 84.0
cases 55 counter/count deltas differing 6 gauge deltas differing 223 new-metric deltas 45
HELP/TYPE lines 90 92 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 321 331 only base [] only head ['litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="bedrock",model="converse/anthropic.claude-3-haiku-20240307-v1:0",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="MODEL_ARM
```
```
== all1
COUNTER real-ok litellm_output_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 4.0 5.0
COUNTER real-ok litellm_spend_metric_total{api_key_alias="r2-key",client_ip="*",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="default",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 1.9600000000000002e-05 2.2100000000000002e-05
COUNTER real-ok litellm_total_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 36.0 37.0
cases 45 counter/count deltas differing 3 gauge deltas differing 27 new-metric deltas 37
HELP/TYPE lines 88 90 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 249 250 only base [] only head ['litellm_provider_filtered_responses_total']
```
```
== all4
COUNTER real-ok litellm_output_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 5.0 6.0
COUNTER real-ok litellm_spend_metric_total{api_key_alias="r2-key",client_ip="*",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="default",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 2.2100000000000002e-05 2.46e-05
COUNTER real-ok litellm_total_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 37.0 38.0
COUNTER real-rec-rsp-st litellm_output_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 14.0 22.0
COUNTER real-rec-rsp-st litellm_spend_metric_total{api_key_alias="r2-key",client_ip="*",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 4.0999999999999994e-05 6.099999999999999e-05
COUNTER real-rec-rsp-st litellm_total_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 34.0 42.0
cases 55 counter/count deltas differing 6 gauge deltas differing 228 new-metric deltas 45
HELP/TYPE lines 96 98 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 304 305 only base [] only head ['litellm_provider_filtered_responses_total']
```
```
== mr1
COUNTER real-ok litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 5.0 8.0
COUNTER real-ok litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="default",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 2.2100000000000002e-05 2.96e-05
COUNTER real-ok litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 37.0 40.0
cases 45 counter/count deltas differing 3 gauge deltas differing 26 new-metric deltas 37
HELP/TYPE lines 82 84 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 248 253 only base [] only head ['litellm_provider_filtered_responses_total{api_provider="anthropic"}', 'litellm_provider_filtered_responses_total{api_provider="bedrock"}', 'litellm_provider_filtered_responses_total{api_provider="gemini"}', 'litellm_provider_filtered_responses_total{api_provider="openai"}', 'litellm_provider_filtered_responses_total{api_provider="text-completion-openai"}']
```
```
== ap1
COUNTER real-rec-chat-st litellm_output_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 45.0 44.0
COUNTER real-rec-chat-st litellm_spend_metric_total{api_key_alias="r2-key",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 0.00012450000000000002 0.00012200000000000001
COUNTER real-rec-chat-st litellm_total_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 85.0 84.0
cases 45 counter/count deltas differing 3 gauge deltas differing 19 new-metric deltas 37
HELP/TYPE lines 84 86 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 261 271 only base [] only head ['litellm_provider_filtered_responses_total{model="claude-haiku-5-5",reason="content_filter"}', 'litellm_provider_filtered_responses_total{model="converse/anthropic.claude-3-haiku-20240307-v1:0",reason="content_filter"}', 'litellm_provider_filtered_responses_total{model="gemini-2.5-flash",reason="MODEL_ARMOR"}', 'litellm_provider_filtered_responses_total{model="gemini-2.5-fl
```
```
== cap2
COUNTER real-ok litellm_output_tokens_metric_total{api_key_alias="other",end_user="other",hashed_api_key="*",model_id="*",org_alias="other",org_id="other",requested_model="other",team="other",team_alias="other",user="other",user_email="other"} 5.0 4.0
COUNTER real-ok litellm_spend_metric_total{api_key_alias="other",client_ip="*",end_user="other",hashed_api_key="*",model_id="*",org_alias="other",org_id="other",requested_model="other",service_tier="other",team="other",team_alias="other",user="other",user_agent="*",user_email="other"} 2.21e-05 1.96e-05
COUNTER real-ok litellm_total_tokens_metric_total{api_key_alias="other",end_user="other",hashed_api_key="*",model_id="*",org_alias="other",org_id="other",requested_model="other",team="other",team_alias="other",user="other",user_email="other"} 37.0 36.0
cases 45 counter/count deltas differing 3 gauge deltas differing 106 new-metric deltas 37
HELP/TYPE lines 88 90 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 155 156 only base [] only head ['litellm_provider_filtered_responses_total']
```
```
== red1
COUNTER real-rec-chat-st litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",metadata_foo="None",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 44.0 45.0
COUNTER real-rec-chat-st litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",metadata_foo="None",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 0.00012200000000000001 0.00012450000000000002
COUNTER real-rec-chat-st litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",metadata_foo="None",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 84.0 85.0
cases 45 counter/count deltas differing 3 gauge deltas differing 22 new-metric deltas 37
HELP/TYPE lines 82 84 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 272 282 only base [] only head ['litellm_provider_filtered_responses_total{api_provider="anthropic",metadata_foo="None",model="claude-haiku-5-5",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="bedrock",metadata_foo="None",model="converse/anthropic.claude-3-haiku-20240307-v1:0",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="gemini",me
```

### Merged tree against the 4-worker base

```
COUNTER real-ok litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 6.0 4.0
COUNTER real-ok litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="default",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 2.46e-05 1.9600000000000002e-05
COUNTER real-ok litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 38.0 36.0
COUNTER real-rec-chat-st litellm_output_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 45.0 44.0
COUNTER real-rec-chat-st litellm_spend_metric_total{api_key_alias="r2-key",api_provider="gemini",client_ip="*",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user",user_agent="*",user_email="None"} 0.00012450000000000002 0.00012200000000000001
COUNTER real-rec-chat-st litellm_total_tokens_metric_total{api_key_alias="r2-key",api_provider="gemini",end_user="None",hashed_api_key="*",model="gemini-2.5-flash",model_id="*",org_alias="None",org_id="None",requested_model="gemini-flash",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 85.0 84.0
cases 55 counter/count deltas differing 6 gauge deltas differing 189 new-metric deltas 45
HELP/TYPE lines 90 92 only base [] only head ["# HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)", '# TYPE litellm_provider_filtered_responses_total counter']
label sets changed []
series keys 321 331 only base [] only head ['litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="bedrock",model="converse/anthropic.claude-3-haiku-20240307-v1:0",reason="content_filter"}', 'litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="MODEL_ARM
```

### Previous head against base, all three labels excluded (first lines)

```
COUNTER gem-chat-PBLOCK litellm_callback_logging_failures_metric_total{callback_name="PrometheusLogger"} None 1.0
COUNTER gem-chat-PBLOCK litellm_deployment_latency_per_output_token_count{api_base="*",api_key_alias="r2-key",hashed_api_key="*",litellm_model_name="gemini-2.5-flash",model_group="gem-s",model_id="*",org_alias="None",org_id="None",team="r2-team",team_alias="r2-team"} 1.0 None
COUNTER gem-chat-PBLOCK litellm_deployment_success_responses_total{api_base="*",api_key_alias="r2-key",client_ip="*",hashed_api_key="*",litellm_model_name="gemini-2.5-flash",model_group="gem-s",model_id="*",requested_model="gem-s",team="r2-team",team_alias="r2-team",user_agent="*"} 1.0 None
COUNTER gem-chat-PBLOCK litellm_deployment_total_requests_total{api_base="*",api_key_alias="r2-key",client_ip="*",hashed_api_key="*",litellm_model_name="gemini-2.5-flash",model_group="gem-s",model_id="*",requested_model="gem-s",team="r2-team",team_alias="r2-team",user_agent="*"} 1.0 None
COUNTER gem-chat-PBLOCK litellm_input_tokens_metric_total{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_id="*",org_alias="None",org_id="None",requested_model="gem-s",team="r2-team",team_alias="r2-team",user="r2-user",user_email="None"} 9.0 None
COUNTER gem-chat-PBLOCK litellm_llm_api_latency_metric_count{api_key_alias="r2-key",end_user="None",hashed_api_key="*",model_group="gem-s",model_id="*",org_alias="None",org_id="None",requested_model="gem-s",service_tier="None",team="r2-team",team_alias="r2-team",user="r2-user"} 1.0 None
cases 45 counter/count deltas differing 475 gauge deltas differing 267 new-metric deltas 0
series keys 249 182 only base ['litellm_deployment_latency_per_output_token_bucket{api_base="*",api_key_alias="r2-key",hashed_api_key="*",le="*",litellm_model_name="converse/anthropic.claude-3-haiku-20240307-v1:0",model_group="bedrock-s",model_id="*",org_alias="None",org_id="None",team="r2-team",tea

log lines with "No label names": 78 at the previous head, 0 at the head
```

### Token metric against the usage in the response body, live cases

body=0 means the response carries no total the script could read.

```
def1 real-ok base metric=38 body=38 head metric=39 body=39
def1 real-rec-chat base metric=40 body=40 head metric=40 body=40
def1 real-rec-chat-st base metric=77 body=0 head metric=84 body=0
def1 real-rec-msg base metric=20 body=20 head metric=20 body=20
def1 real-rec-msg-st base metric=44 body=44 head metric=42 body=42
def1 real-rec-rsp base metric=20 body=20 head metric=20 body=20
def1 real-rec-rsp-st base metric=35 body=35 head metric=42 body=42
def1 real-rec-gc base metric=20 body=20 head metric=20 body=20
def1 real-rec-gc-st base metric=42 body=42 head metric=42 body=42
def1 real-rec-text base metric=20 body=20 head metric=20 body=20
def1 real-rec-pass base metric=0 body=0 head metric=0 body=0
def1 real-rec-pass-st base metric=0 body=0 head metric=0 body=0
def1 real-openai base metric=17 body=17 head metric=17 body=17
def1 real-openai-rsp base metric=18 body=0 head metric=18 body=0
def1 real-claude base metric=22 body=22 head metric=22 body=22
all1 real-ok base metric=36 body=36 head metric=37 body=37
all1 real-rec-chat base metric=40 body=40 head metric=40 body=40
all1 real-rec-chat-st base metric=84 body=0 head metric=84 body=0
all1 real-rec-msg base metric=20 body=20 head metric=20 body=20
mr1 real-ok base metric=37 body=37 head metric=40 body=40
mr1 real-rec-chat base metric=40 body=40 head metric=40 body=40
mr1 real-rec-chat-st base metric=84 body=0 head metric=84 body=0
mr1 real-rec-msg base metric=20 body=20 head metric=20 body=20
ap1 real-ok base metric=38 body=38 head metric=38 body=38
ap1 real-rec-chat base metric=40 body=40 head metric=40 body=40
ap1 real-rec-chat-st base metric=85 body=0 head metric=84 body=0
ap1 real-rec-msg base metric=20 body=20 head metric=20 body=20
```

### In-process settings run, head against base (F is the new metric)

```
none                       base  errors=0 [] existing_series=422  new={}
none                       head  errors=0 [] existing_series=422 only_base=0 only_head=0 changed=0 new={'F{"api_provider": "gemini", "model": "m0", "reason": "SAFETY"}': 1.0, 'F{"api_provider": "gemini", "model": "m2", "reason": "SPII"}': 1.0, 'F{"api_provider": "gemini", "model": "m4", "reason": "RECITATION"}': 1.0}
excl:model                 base  errors=0 [] existing_series=422  new={}
excl:model                 head  errors=0 [] existing_series=422 only_base=0 only_head=0 changed=0 new={'F{"api_provider": "gemini", "reason": "SAFETY"}': 1.0, 'F{"api_provider": "gemini", "reason": "SPII"}': 1.0, 'F{"api_provider": "gemini", "reason": "RECITATION"}': 1.0}
excl:api_provider          base  errors=0 [] existing_series=424  new={}
excl:api_provider          head  errors=0 [] existing_series=424 only_base=0 only_head=0 changed=0 new={'F{"model": "m0", "reason": "SAFETY"}': 1.0, 'F{"model": "m2", "reason": "SPII"}': 1.0, 'F{"model": "m4", "reason": "RECITATION"}': 1.0}
excl:reason                base  errors=0 [] existing_series=422  new={}
excl:reason                head  errors=0 [] existing_series=422 only_base=0 only_head=0 changed=0 new={'F{"api_provider": "gemini", "model": "m0"}': 1.0, 'F{"api_provider": "gemini", "model": "m2"}': 1.0, 'F{"api_provider": "gemini", "model": "m4"}': 1.0}
excl:model+api_provider    base  errors=0 [] existing_series=440  new={}
excl:model+api_provider    head  errors=0 [] existing_series=440 only_base=0 only_head=0 changed=0 new={'F{"reason": "SAFETY"}': 1.0, 'F{"reason": "SPII"}': 1.0, 'F{"reason": "RECITATION"}': 1.0}
excl:model+reason          base  errors=0 [] existing_series=422  new={}
excl:model+reason          head  errors=0 [] existing_series=422 only_base=0 only_head=0 changed=0 new={'F{"api_provider": "gemini"}': 3.0}
excl:api_provider+reason   base  errors=0 [] existing_series=424  new={}
excl:api_provider+reason   head  errors=0 [] existing_series=424 only_base=0 only_head=0 changed=0 new={'F{"model": "m0"}': 1.0, 'F{"model": "m2"}': 1.0, 'F{"model": "m4"}': 1.0}
excl:model+api_provider+reason base  errors=0 [] existing_series=440  new={}
excl:model+api_provider+reason head  errors=0 [] existing_series=440 only_base=0 only_head=0 changed=0 new={'F{}': 3.0}
all3+cap2                  base  errors=0 [] existing_series=230  new={}
all3+cap2                  head  errors=0 [] existing_series=230 only_base=0 only_head=0 changed=0 new={'F{}': 3.0}
cap2                       base  errors=0 [] existing_series=212  new={}
cap2                       head  errors=0 [] existing_series=212 only_base=0 only_head=0 changed=0 new={'F{"api_provider": "gemini", "model": "m0", "reason": "SAFETY"}': 1.0, 'F{"api_provider": "gemini", "model": "m2", "reason": "SPII"}': 1.0, 'F{"api_provider": "other", "model": "other", "reason": "other"}': 1.0}
reason+cap2                base  errors=0 [] existing_series=212  new={}
reason+cap2                head  errors=0 [] existing_series=212 only_base=0 only_head=0 changed=0 new={'F{"api_provider": "gemini", "model": "m0"}': 1.0, 'F{"api_provider": "gemini", "model": "m2"}': 1.0, 'F{"api_provider": "other", "model": "other"}': 1.0}
all3+ttl                   base  errors=0 [] existing_series=440  new={}
all3+ttl                   head  errors=0 [] existing_series=440 only_base=0 only_head=0 changed=0 new={'F{}': 3.0}
all3+custom                base  errors=0 [] existing_series=439  new={}
all3+custom                head  errors=0 [] existing_series=439 only_base=0 only_head=0 changed=0 new={'F{"metadata_foo": "bar"}': 3.0}
all3+stream                base  errors=0 [] existing_series=440  new={}
all3+stream                head  errors=0 [] existing_series=440 only_base=0 only_head=0 changed=0 new={'F{}': 3.0}
all3+tags                  base  errors=0 [] existing_series=439  new={}
all3+tags                  head  errors=0 [] existing_series=439 only_base=0 only_head=0 changed=0 new={'F{"tag_t1": "false"}': 3.0}
allow-other                base  errors=0 [] existing_series=6  new={}
allow-other                head  errors=0 [] existing_series=6 only_base=0 only_head=0 changed=0 new={}
excl-metric(head only)     base  INIT 'ValueError: Prometheus exclude configuration validation failed:\nInvalid metric name in prometheus_exclude_metrics: litellm_provider_filtered_responses_total'
excl-metric(head only)     head  errors=0 [] existing_series=440  new={}
allow-new(head only)       base  INIT 'ValueError: Configuration validation failed:\nInvalid metric name: litellm_provider_filtered_responses_total'
allow-new(head only)       head  errors=6 ['ValueError: No label names were set when constructing counter:litellm_total_tokens_metric'] existing_series=1  new={'F{}': 3.0}
```

### In-process settings run, previous head, failing settings only

```
excl:model+api_provider+reason prev  errors=3 ['ValueError: No label names were set when constructing counter:litellm_provider_filtered_responses'] existing_series=239 only_base=201 only_prev=0 changed=0 new={'F{}': 0.0}
all3+cap2                  prev  errors=3 ['ValueError: No label names were set when constructing counter:litellm_provider_filtered_responses'] existing_series=230 only_base=67 only_prev=67 changed=43 new={'F{}': 0.0}
all3+ttl                   prev  errors=3 ['ValueError: No label names were set when constructing counter:litellm_provider_filtered_responses'] existing_series=239 only_base=201 only_prev=0 changed=0 new={'F{}': 0.0}
all3+stream                prev  errors=3 ['ValueError: No label names were set when constructing counter:litellm_provider_filtered_responses'] existing_series=239 only_base=201 only_prev=0 changed=0 new={'F{}': 0.0}
allow-new(head only)       prev  errors=6 ['ValueError: No label names were set when constructing counter:litellm_provider_filtered_responses', 'ValueError: No label names were set when constructing counter:litellm_total_tokens_metric'] existing_series=1  new={'F{}': 0.0}
```

### Default config, per case, base

```
team 200 user 200 key 200
ok-chat {'200': 8} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=8 tok=96 proxy=8 fail=0 lat=8 dep_ok=8
gem-chat-PBLOCK {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PBLOCK-st {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-PBLOCK {'200': 1} ['"stop_reason":"refusal"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-PBLOCK-st {'200': 1} ['"stop_reason": "refusal"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-PBLOCK {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-PBLOCK-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-PBLOCK {'200': 1} ['"blockReason":"PROHIBITED_CONTENT"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-PBLOCK-st {'200': 1} ['"blockReason": "PROHIBITED_CONTENT"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CSAFE {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CSAFE-st {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-CSAFE {'200': 1} ['"stop_reason":"refusal"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-CSAFE-st {'200': 1} ['"stop_reason": "refusal"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-CSAFE {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-CSAFE-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-CSAFE {'200': 1} ['"finishReason":"SAFETY"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-CSAFE-st {'200': 1} ['"finishReason": "SAFETY"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PARMOR {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PNEW {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CNEW {'200': 1} ['"finish_reason":"stop"', '"native_finish_reason":"SOME_FUTURE_REASON"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-TWO {'200': 1} ['"finish_reason":"content_filter"', '"finish_reason":"stop"', '"native_finish_reason":"SPII"', '"native_finish_reason":"STOP"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-MAXT {'200': 1} ['"finish_reason":"length"', '"native_finish_reason":"MAX_TOKENS"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-text-CSAFE {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
claude-chat-refusal {'200': 1} ['"finish_reason":"content_filter"', '"stop_reason":"refusal"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-chat-refusal-st {'200': 1} ['"finish_reason":"content_filter"', '"stop_reason":"refusal"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-msg-refusal {'200': 1} ['"stop_reason":"refusal"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-msg-refusal-st {'200': 1} ['"stop_reason": "refusal"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-rsp-refusal {'200': 1} ['"incomplete_details":{"reason":"content_filter"}', '"stop_reason":"refusal"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-rsp-refusal-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}', '"stop_reason":"refusal"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
openai-chat-cf {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
openai-chat-cf-st {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
openai-msg-cf {'200': 1} ['"stop_reason":"max_tokens"'] {} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-msg-cf-st {'200': 1} ['"stop_reason": "max_tokens"'] {} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-rsp-cf {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-rsp-cf-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-text-cf {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
bedrock-intervened {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
embed {'200': 1} [] {} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
ok-stream {'200': 2} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=2 tok=24 proxy=2 fail=0 lat=2 dep_ok=2
ok-msg {'200': 1} ['"stop_reason":"end_turn"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
ok-openai {'200': 1} ['"finish_reason":"stop"'] {} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
guard-pre {'200': 1} ['"finish_reason":"content_filter"'] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
guard-pre-st {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=15 proxy=2 fail=1 lat=1 dep_ok=1
guard-pre-msg {'200': 1} ['"stop_reason":"end_turn"'] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
guard-post {'200': 1} ['"finish_reason":"content_filter"'] {} req=0 tok=12 proxy=1 fail=1 lat=0 dep_ok=0
cpf-chat {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=22 proxy=1 fail=0 lat=1 dep_ok=1
cpf-chat-st {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
cpf-msg {'200': 1} ['"stop_reason":"max_tokens"'] {} req=1 tok=21 proxy=1 fail=0 lat=1 dep_ok=1
cache-cf {'200': 8} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {} req=8 tok=96 proxy=8 fail=0 lat=8 dep_ok=8
cache-ok {'200': 8} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=8 tok=96 proxy=8 fail=0 lat=8 dep_ok=8
read-back {'200': 4} ['"incomplete_details":{"reason":"content_filter"}'] {} req=4 tok=36 proxy=4 fail=0 lat=4 dep_ok=4
disconnect {'200': 1} [] {} req=1 tok=14 proxy=1 fail=0 lat=1 dep_ok=1
slow {'408': 1} [] {} req=0 tok=8 proxy=1 fail=1 lat=0 dep_ok=0
unknown-model {'400': 1} [] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
burst {'200': 40} ['"finish_reason":"content_filter"'] {} req=40 tok=480 proxy=40 fail=0 lat=40 dep_ok=40
real-ok {'200': 4} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=4 tok=38 proxy=4 fail=0 lat=4 dep_ok=4
real-rec-chat {'200': 2} ['"finish_reason":"content_filter"', '"native_finish_reason":"RECITATION"'] {} req=2 tok=40 proxy=2 fail=0 lat=2 dep_ok=2
real-rec-chat-st {'200': 2} ['"finish_reason":"content_filter"', '"native_finish_reason":"RECITATION"'] {} req=2 tok=77 proxy=2 fail=0 lat=2 dep_ok=2
real-rec-msg {'200': 1} ['"stop_reason":"refusal"'] {} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-msg-st {'200': 1} ['"stop_reason": "refusal"'] {} req=1 tok=44 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-rsp {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-rsp-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {} req=1 tok=35 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-gc {'200': 1} ['"finishReason":"RECITATION"'] {} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-gc-st {'200': 1} ['"finishReason": "RECITATION"'] {} req=1 tok=42 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-text {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-pass {'401': 1} [] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
real-rec-pass-st {'401': 1} [] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
real-openai {'200': 1} ['"finish_reason":"stop"'] {} req=1 tok=17 proxy=1 fail=0 lat=1 dep_ok=1
real-openai-rsp {'200': 1} [] {} req=1 tok=18 proxy=1 fail=0 lat=1 dep_ok=1
real-claude {'200': 1} ['"stop_reason":"end_turn"'] {} req=1 tok=22 proxy=1 fail=0 lat=1 dep_ok=1
```

### Default config, per case, head

```
team 200 user 200 key 200
ok-chat {'200': 8} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=8 tok=96 proxy=8 fail=0 lat=8 dep_ok=8
gem-chat-PBLOCK {'200': 1} ['"finish_reason":"content_filter"'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PBLOCK-st {'200': 1} ['"finish_reason":"content_filter"'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-PBLOCK {'200': 1} ['"stop_reason":"refusal"'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-PBLOCK-st {'200': 1} ['"stop_reason": "refusal"'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-PBLOCK {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-PBLOCK-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-PBLOCK {'200': 1} ['"blockReason":"PROHIBITED_CONTENT"'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-PBLOCK-st {'200': 1} ['"blockReason": "PROHIBITED_CONTENT"'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CSAFE {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CSAFE-st {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-CSAFE {'200': 1} ['"stop_reason":"refusal"'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-CSAFE-st {'200': 1} ['"stop_reason": "refusal"'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-CSAFE {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-CSAFE-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-CSAFE {'200': 1} ['"finishReason":"SAFETY"'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-CSAFE-st {'200': 1} ['"finishReason": "SAFETY"'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PARMOR {'200': 1} ['"finish_reason":"content_filter"'] {gemini/gemini-2.5-flash/MODEL_ARMOR: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PNEW {'200': 1} ['"finish_reason":"content_filter"'] {gemini/gemini-2.5-flash/content_filter: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CNEW {'200': 1} ['"finish_reason":"stop"', '"native_finish_reason":"SOME_FUTURE_REASON"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-TWO {'200': 1} ['"finish_reason":"content_filter"', '"finish_reason":"stop"', '"native_finish_reason":"SPII"', '"native_finish_reason":"STOP"'] {gemini/gemini-2.5-flash/SPII: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-MAXT {'200': 1} ['"finish_reason":"length"', '"native_finish_reason":"MAX_TOKENS"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-text-CSAFE {'200': 1} ['"finish_reason":"content_filter"'] {gemini/gemini-2.5-flash/content_filter: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
claude-chat-refusal {'200': 1} ['"finish_reason":"content_filter"', '"stop_reason":"refusal"'] {anthropic/claude-haiku-5-5/content_filter: 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-chat-refusal-st {'200': 1} ['"finish_reason":"content_filter"', '"stop_reason":"refusal"'] {anthropic/claude-haiku-5-5/content_filter: 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-msg-refusal {'200': 1} ['"stop_reason":"refusal"'] {anthropic/claude-haiku-5-5/content_filter: 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-msg-refusal-st {'200': 1} ['"stop_reason": "refusal"'] {anthropic/claude-haiku-5-5/content_filter: 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-rsp-refusal {'200': 1} ['"incomplete_details":{"reason":"content_filter"}', '"stop_reason":"refusal"'] {anthropic/claude-haiku-5-5/content_filter: 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-rsp-refusal-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}', '"stop_reason":"refusal"'] {anthropic/claude-haiku-5-5/content_filter: 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
openai-chat-cf {'200': 1} ['"finish_reason":"content_filter"'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
openai-chat-cf-st {'200': 1} ['"finish_reason":"content_filter"'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
openai-msg-cf {'200': 1} ['"stop_reason":"max_tokens"'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-msg-cf-st {'200': 1} ['"stop_reason": "max_tokens"'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-rsp-cf {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-rsp-cf-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-text-cf {'200': 1} ['"finish_reason":"content_filter"'] {text-completion-openai/gpt-3.5-turbo-instruct/content_filter: 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
bedrock-intervened {'200': 1} ['"finish_reason":"content_filter"'] {bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0/content_filter: 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
embed {'200': 1} [] {} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
ok-stream {'200': 2} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=2 tok=24 proxy=2 fail=0 lat=2 dep_ok=2
ok-msg {'200': 1} ['"stop_reason":"end_turn"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
ok-openai {'200': 1} ['"finish_reason":"stop"'] {} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
guard-pre {'200': 1} ['"finish_reason":"content_filter"'] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
guard-pre-st {'200': 1} ['"finish_reason":"content_filter"'] {} req=1 tok=15 proxy=2 fail=1 lat=1 dep_ok=1
guard-pre-msg {'200': 1} ['"stop_reason":"end_turn"'] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
guard-post {'200': 1} ['"finish_reason":"content_filter"'] {} req=0 tok=12 proxy=1 fail=1 lat=0 dep_ok=0
cpf-chat {'200': 1} ['"finish_reason":"content_filter"'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=22 proxy=1 fail=0 lat=1 dep_ok=1
cpf-chat-st {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {gemini/gemini-2.5-flash/SAFETY: 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
cpf-msg {'200': 1} ['"stop_reason":"max_tokens"'] {openai/gpt-5.4-mini/content_filter: 1.0} req=1 tok=21 proxy=1 fail=0 lat=1 dep_ok=1
cache-cf {'200': 8} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {gemini/gemini-2.5-flash/SAFETY: 8.0} req=8 tok=96 proxy=8 fail=0 lat=8 dep_ok=8
cache-ok {'200': 8} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=8 tok=96 proxy=8 fail=0 lat=8 dep_ok=8
read-back {'200': 4} ['"incomplete_details":{"reason":"content_filter"}'] {openai/gpt-5.4-mini/content_filter: 1.0} req=4 tok=36 proxy=4 fail=0 lat=4 dep_ok=4
disconnect {'200': 1} [] {} req=1 tok=14 proxy=1 fail=0 lat=1 dep_ok=1
slow {'408': 1} [] {} req=0 tok=8 proxy=1 fail=1 lat=0 dep_ok=0
unknown-model {'400': 1} [] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
burst {'200': 40} ['"finish_reason":"content_filter"'] {gemini/gemini-2.5-flash/PROHIBITED_CONTENT: 40.0} req=40 tok=480 proxy=40 fail=0 lat=40 dep_ok=40
real-ok {'200': 4} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=4 tok=39 proxy=4 fail=0 lat=4 dep_ok=4
real-rec-chat {'200': 2} ['"finish_reason":"content_filter"', '"native_finish_reason":"RECITATION"'] {gemini/gemini-2.5-flash/RECITATION: 2.0} req=2 tok=40 proxy=2 fail=0 lat=2 dep_ok=2
real-rec-chat-st {'200': 2} ['"finish_reason":"content_filter"', '"native_finish_reason":"RECITATION"'] {gemini/gemini-2.5-flash/RECITATION: 2.0} req=2 tok=84 proxy=2 fail=0 lat=2 dep_ok=2
real-rec-msg {'200': 1} ['"stop_reason":"refusal"'] {gemini/gemini-2.5-flash/RECITATION: 1.0} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-msg-st {'200': 1} ['"stop_reason": "refusal"'] {gemini/gemini-2.5-flash/RECITATION: 1.0} req=1 tok=42 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-rsp {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {gemini/gemini-2.5-flash/RECITATION: 1.0} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-rsp-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {gemini/gemini-2.5-flash/RECITATION: 1.0} req=1 tok=42 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-gc {'200': 1} ['"finishReason":"RECITATION"'] {gemini/gemini-2.5-flash/RECITATION: 1.0} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-gc-st {'200': 1} ['"finishReason": "RECITATION"'] {gemini/gemini-3.5-flash-lite/RECITATION: 1.0} req=1 tok=42 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-text {'200': 1} ['"finish_reason":"content_filter"'] {gemini/gemini-2.5-flash/content_filter: 1.0} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
real-rec-pass {'401': 1} [] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
real-rec-pass-st {'401': 1} [] {} req=0 tok=0 proxy=1 fail=1 lat=0 dep_ok=0
real-openai {'200': 1} ['"finish_reason":"stop"'] {} req=1 tok=17 proxy=1 fail=0 lat=1 dep_ok=1
real-openai-rsp {'200': 1} [] {} req=1 tok=18 proxy=1 fail=0 lat=1 dep_ok=1
real-claude {'200': 1} ['"stop_reason":"end_turn"'] {} req=1 tok=22 proxy=1 fail=0 lat=1 dep_ok=1
```

### All three labels excluded, per case, head

```
team 200 user 200 key 200
ok-chat {'200': 8} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=8 tok=96 proxy=8 fail=0 lat=8 dep_ok=8
gem-chat-PBLOCK {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PBLOCK-st {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-PBLOCK {'200': 1} ['"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-PBLOCK-st {'200': 1} ['"stop_reason": "refusal"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-PBLOCK {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-PBLOCK-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-PBLOCK {'200': 1} ['"blockReason":"PROHIBITED_CONTENT"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-PBLOCK-st {'200': 1} ['"blockReason": "PROHIBITED_CONTENT"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CSAFE {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CSAFE-st {'200': 1} ['"finish_reason":"content_filter"', '"native_finish_reason":"SAFETY"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-CSAFE {'200': 1} ['"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-msg-CSAFE-st {'200': 1} ['"stop_reason": "refusal"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-CSAFE {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-rsp-CSAFE-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-CSAFE {'200': 1} ['"finishReason":"SAFETY"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-gc-CSAFE-st {'200': 1} ['"finishReason": "SAFETY"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PARMOR {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-PNEW {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-CNEW {'200': 1} ['"finish_reason":"stop"', '"native_finish_reason":"SOME_FUTURE_REASON"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-TWO {'200': 1} ['"finish_reason":"content_filter"', '"finish_reason":"stop"', '"native_finish_reason":"SPII"', '"native_finish_reason":"STOP"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-chat-MAXT {'200': 1} ['"finish_reason":"length"', '"native_finish_reason":"MAX_TOKENS"'] {} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
gem-text-CSAFE {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=12 proxy=1 fail=0 lat=1 dep_ok=1
claude-chat-refusal {'200': 1} ['"finish_reason":"content_filter"', '"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-chat-refusal-st {'200': 1} ['"finish_reason":"content_filter"', '"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-msg-refusal {'200': 1} ['"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-msg-refusal-st {'200': 1} ['"stop_reason": "refusal"'] {'F': 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-rsp-refusal {'200': 1} ['"incomplete_details":{"reason":"content_filter"}', '"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
claude-rsp-refusal-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}', '"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
openai-chat-cf {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
openai-chat-cf-st {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
openai-msg-cf {'200': 1} ['"stop_reason":"max_tokens"'] {'F': 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-msg-cf-st {'200': 1} ['"stop_reason": "max_tokens"'] {'F': 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-rsp-cf {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {'F': 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-rsp-cf-st {'200': 1} ['"incomplete_details":{"reason":"content_filter"}'] {'F': 1.0} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
openai-text-cf {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
bedrock-intervened {'200': 1} ['"finish_reason":"content_filter"'] {'F': 1.0} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
embed {'200': 1} [] {} req=1 tok=9 proxy=1 fail=0 lat=1 dep_ok=1
ok-stream {'200': 2} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=2 tok=24 proxy=2 fail=0 lat=2 dep_ok=2
ok-msg {'200': 1} ['"stop_reason":"end_turn"'] {} req=1 tok=11 proxy=1 fail=0 lat=1 dep_ok=1
ok-openai {'200': 1} ['"finish_reason":"stop"'] {} req=1 tok=10 proxy=1 fail=0 lat=1 dep_ok=1
real-ok {'200': 4} ['"finish_reason":"stop"', '"native_finish_reason":"STOP"'] {} req=4 tok=37 proxy=4 fail=0 lat=4 dep_ok=4
real-rec-chat {'200': 2} ['"finish_reason":"content_filter"', '"native_finish_reason":"RECITATION"'] {'F': 2.0} req=2 tok=40 proxy=2 fail=0 lat=2 dep_ok=2
real-rec-chat-st {'200': 2} ['"finish_reason":"content_filter"', '"native_finish_reason":"RECITATION"'] {'F': 2.0} req=2 tok=84 proxy=2 fail=0 lat=2 dep_ok=2
real-rec-msg {'200': 1} ['"stop_reason":"refusal"'] {'F': 1.0} req=1 tok=20 proxy=1 fail=0 lat=1 dep_ok=1
```

### Live Gemini passthrough on the shared 2-worker proxies

Copied from the run log and shortened to the status, the finish reason and the two counters.

```
base generateContent 200 RECITATION | requests 18 -> 19
base streamGenerateContent 200 RECITATION | requests 19 -> 20
head generateContent 200 RECITATION | requests 18 -> 19, filtered 11 -> 12
head streamGenerateContent 200 RECITATION | requests 19 -> 20, filtered 12 -> 13
```

### Outbound requests, bodies and headers, default config

```
scripted requests 113 111 only base ['["GET", "/v1/models", {"accept": "*/*", "accept-encoding": "identity", "authorization": "<redacted>", "connection": "keep-alive", "host": "127.0.0.1:PORT"}, ""]', '["POST", "/models/gemini-2.5-flash:generateContent", {"accept": "*/*", "accept-encoding": "gzip, deflate", "connection": "keep-alive", "content-length": "65", "content-type": "application/json", "host": "127.0.0.1:PORT
gemini requests 15 15 only base [] only head [] header names differ set()
body shape differs def1/real-rec-chat-st.base.0
bodies compared 136 shape diffs 1 header-name diffs 0
```

### Spend rows, base then head: call type, provider, model, status, cache hit, count

```
acompletion||gem-s|failure|False|2
acompletion||gem-s|failure|True|1
acompletion||unknown-model|failure|False|1
acompletion|anthropic|anthropic/claude-haiku-5-5|success|False|1
acompletion|anthropic|anthropic/claude-haiku-5-5|success|None|1
acompletion|bedrock|bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0|success|None|1
acompletion|gemini|gemini/gemini-2.5-flash|failure|False|3
acompletion|gemini|gemini/gemini-2.5-flash|success|False|8
acompletion|gemini|gemini/gemini-2.5-flash|success|None|72
acompletion|gemini|gemini/gemini-2.5-flash|success|True|7
acompletion|openai|openai/gpt-5.4-mini|success|None|2
aembedding|openai|openai/text-embedding-3-small|success|None|1
agenerate_content|gemini|gemini/gemini-2.5-flash|success|None|3
agenerate_content_stream|gemini|gemini/gemini-2.5-flash|success|False|3
aget_responses|openai|openai/gpt-5.4-mini|success|None|3
anthropic_messages||claude-s|failure|False|1
anthropic_messages|anthropic|anthropic/claude-haiku-5-5|success|None|2
anthropic_messages|gemini|gemini/gemini-2.5-flash|success|False|3
anthropic_messages|gemini|gemini/gemini-2.5-flash|success|None|3
anthropic_messages|openai|openai/gpt-5.4-mini|success|None|2
aresponses|anthropic|anthropic/claude-haiku-5-5|success|False|1
aresponses|anthropic|anthropic/claude-haiku-5-5|success|None|1
aresponses|gemini|gemini/gemini-2.5-flash|success|False|3
aresponses|gemini|gemini/gemini-2.5-flash|success|None|3
aresponses|openai|openai/gpt-5.4-mini|success|None|4
atext_completion|gemini|gemini/gemini-2.5-flash|success|None|2

acompletion||gem-s|failure|False|2
acompletion||gem-s|failure|True|1
acompletion||unknown-model|failure|False|1
acompletion|anthropic|anthropic/claude-haiku-5-5|success|False|1
acompletion|anthropic|anthropic/claude-haiku-5-5|success|None|1
acompletion|bedrock|bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0|success|None|1
acompletion|gemini|gemini/gemini-2.5-flash|failure|False|2
acompletion|gemini|gemini/gemini-2.5-flash|success|False|8
acompletion|gemini|gemini/gemini-2.5-flash|success|None|71
acompletion|gemini|gemini/gemini-2.5-flash|success|True|7
acompletion|openai|openai/gpt-5.4-mini|success|None|2
aembedding|openai|openai/text-embedding-3-small|success|None|1
agenerate_content|gemini|gemini/gemini-2.5-flash|success|None|3
agenerate_content_stream|gemini|gemini/gemini-2.5-flash|success|False|3
aget_responses|openai|openai/gpt-5.4-mini|success|None|3
anthropic_messages||claude-s|failure|False|1
anthropic_messages|anthropic|anthropic/claude-haiku-5-5|success|None|2
anthropic_messages|gemini|gemini/gemini-2.5-flash|success|False|3
anthropic_messages|gemini|gemini/gemini-2.5-flash|success|None|3
anthropic_messages|openai|openai/gpt-5.4-mini|success|None|2
aresponses|anthropic|anthropic/claude-haiku-5-5|success|False|1
aresponses|anthropic|anthropic/claude-haiku-5-5|success|None|1
aresponses|gemini|gemini/gemini-2.5-flash|success|False|3
aresponses|gemini|gemini/gemini-2.5-flash|success|None|3
aresponses|openai|openai/gpt-5.4-mini|success|None|4
atext_completion|gemini|gemini/gemini-2.5-flash|success|None|2
```

### Postgres pause

```
  before base filtered= requests=132 tokens=1781 latency_count=132 proxy_total=140
  before head filtered=97 requests=132 tokens=1794 latency_count=132 proxy_total=140
base healthy http=200 0.175725s
head healthy http=200 0.226118s
  healthy base filtered= requests=133 tokens=1793 latency_count=133 proxy_total=141
  healthy head filtered=98 requests=133 tokens=1806 latency_count=133 proxy_total=141
risk2-61169-pg
head faulted http=503 21.720237s
base faulted http=503 40.232579s
  faulted base filtered= requests=133 tokens=1793 latency_count=133 proxy_total=142
  faulted head filtered=98 requests=133 tokens=1806 latency_count=133 proxy_total=142
risk2-61169-pg
head recovered http=503 0.208709s
base recovered http=200 0.400939s
  recovered base filtered= requests=134 tokens=1805 latency_count=134 proxy_total=143
  recovered head filtered=98 requests=133 tokens=1806 latency_count=133 proxy_total=143

base cycle1-faulted http=503 32.143625s
head cycle1-faulted http=503 40.120987s
base cycle1-recover1 http=503 0.132338s
head cycle1-recover1 http=200 0.330692s
base cycle1-recover2 http=503 0.081322s
head cycle1-recover2 http=200 0.111857s
base cycle1-recover3 http=503 0.086211s
head cycle1-recover3 http=200 0.105609s
base cycle1-recover4 http=503 0.089354s
head cycle1-recover4 http=200 0.091052s
base cycle1-recover5 http=503 0.106722s
head cycle1-recover5 http=200 0.111835s
head cycle1-recover6 http=200 0.092754s
base cycle1-recover6 http=503 0.103455s
base cycle2-faulted http=503 25.350325s
head cycle2-faulted http=503 40.144481s
base cycle2-recover1 http=503 0.244107s
head cycle2-recover1 http=200 0.244268s
base cycle2-recover2 http=503 0.143101s
head cycle2-recover2 http=200 0.158027s
base cycle2-recover3 http=503 0.092829s
head cycle2-recover3 http=200 0.112790s
base cycle2-recover4 http=503 0.116070s
head cycle2-recover4 http=200 0.113384s
base cycle2-recover5 http=503 0.119999s
head cycle2-recover5 http=200 0.223495s
head cycle2-recover6 http=200 0.143269s
base cycle2-recover6 http=503 0.145530s
head cycle3-faulted http=503 15.157393s
base cycle3-faulted http=503 40.217362s
head cycle3-recover1 http=503 0.214488s
base cycle3-recover1 http=200 0.531842s
head cycle3-recover2 http=503 0.131726s
base cycle3-recover2 http=200 0.155160s
head cycle3-recover3 http=503 0.103749s
base cycle3-recover3 http=200 0.120855s
base cycle3-recover4 http=200 0.123473s
head cycle3-recover4 http=503 0.277247s
base cycle3-recover5 http=200 0.194296s
head cycle3-recover5 http=200 0.194931s
base cycle3-recover6 http=200 0.112522s
head cycle3-recover6 http=200 0.132513s
FDONE
```

### Unit and crate tests

```
236 passed, 28 warnings in 22.95s
1184 passed, 76 warnings in 24.46s
test result: ok. 182 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s
test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```
