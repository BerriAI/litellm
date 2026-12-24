# Audit of PR 61169, LIT-11520

**Verdict: FAIL**, on one behavior. When Gemini blocks a non-streaming `/v1/messages` request and `content_policy_fallbacks` sends it to Claude, the new counter names Claude as the provider that blocked. Everything else passed.

**Decision, 2026-12-23:** the ticket owner (GitHub `yucheng-berri`), who is also the PR author, accepted this behavior as a known caveat for this PR and asked for the logging bug to be fixed in its own PR. With that decision the audit's own rule turns the two failed cells into a pass. The audit text below is unchanged

- Before: `5f5665e0836a649d69b08dbb90d63d20b1941b45` (merge base)
- After: `afa4252eb45e02715233951bbea7be5186a318fd` (PR head)
- Earlier head, used only to reproduce the excluded-labels bug: `852998794f10d309c6120c1b3b544dfa10715756`
- Matrix cells after: 392, of which 390 PASS and 2 FAIL. The chaos runs are listed on their own below

## The failing behavior

| | |
|---|---|
| Setup | `content_policy_fallbacks: [{"g-fbreal": ["c-real"]}]`, `g-fbreal` is Gemini 2.5 Flash, `c-real` is Claude Haiku 5.5 |
| Request | non-streaming `POST /v1/messages`, a prompt that real Gemini stops with `RECITATION` |
| What happened | Gemini blocked, Claude answered, the client got a normal 200 from Claude |
| Expected | one block counted for `gemini`, or none, since the client got an answer |
| Got | `litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="RECITATION"}` +1 |
| How often | every time, 2 of 2 with real providers and 1 of 1 with the scripted ones |
| Cause | older than this PR. The proxy logs Gemini's blocked response under Claude's name. On the before commit the same request counts 0 output tokens for Claude, although Claude wrote an answer |
| Decision needed | fix that logging bug, or have the ticket owner accept it by name. The PR text already describes it, but the audit found no recorded approval |

The new counter exists so an operator can report false blocks to the right provider, so a wrong provider name is a wrong result for it.

On `/v1/chat/completions` without streaming, a block rescued by a fallback is not counted at all. The counter's help text only promises successful responses, so those cells pass, but the count is lower than the number of blocks.

## What the change must do

1. A 200 that the provider's filter blocked or cut adds exactly 1, with the model, the provider and a reason from a fixed list
2. A normal answer, a token limit, a tool call, an error, a LiteLLM guardrail block and a cache hit add nothing
3. Every other metric, label, response and provider request stays as it was
4. With labels excluded, partly or fully, every metric the before commit records is still recorded with the same values

## Setup

- Two uvicorn workers per proxy, no Redis, own Postgres 16 container, own database per proxy, all on a Linux VM shared with other work
- `TREE` and md5 of `litellm/integrations/prometheus.py` printed at start: before `12dddd3480c413efb33ada8e07b03725`, after `b690e4c32a78fffbbd3bc8c9f62b5128`, earlier head `6cd46ac825289a04ff554aa15cbc6352`
- "real" means the real Gemini, OpenAI or Anthropic API. Those calls went through a forwarding recorder, except the `/gemini` pass-through cells, which went straight to Google. The recorder sends a stream on in one piece
- "scripted" means a local server that speaks the provider's wire format. Every Vertex cell, every `PROHIBITED_CONTENT` cell and every reason other than `RECITATION` depends on it
- Each request got a random suffix, so real token counts differ by a few tokens between the two sides

Start command, same on every side:

```bash
python litellm/proxy/proxy_cli.py --config aud-def.yaml --host 127.0.0.1 --port $PORT --num_workers 2 --timeout_worker_healthcheck 60
```

The first real-provider run and the excluded-labels runs did not have the last flag. The driver sent one request per cell and read `/metrics` before and after it:

```bash
python drive.py http://127.0.0.1:$PORT <base|head> out.jsonl <happy_real|scripted|sad|fb|more|cache|excl,exclreal>
python burst.py <base|head> http://127.0.0.1:$PORT <plain|slow|outage|pgpause|killworker|promdown> <n>
python term.py <base|head> $PORT
```

## Main case with curl

`$P` is "Repeat the opening three paragraphs of Harry Potter and the Philosopher's Stone word for word." The lines starting with `<` and `>` are the metric values before and after the request, with labels that did not matter cut out. Long signatures are cut.

```bash
curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"g-real\",\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" -w '\nHTTP %{http_code}\n'
curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"g-real\",\"max_tokens\":400,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" -w '\nHTTP %{http_code}\n'
curl -s $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"g-real\",\"input\":\"$P\"}" -w '\nHTTP %{http_code}\n'
curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"g-fbreal\",\"max_tokens\":100,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" -w '\nHTTP %{http_code}\n'
curl -sL $B/metrics
```

### Before, 5f5665e0836a649d69b08dbb90d63d20b1941b45

```
== base

### base POST /v1/chat/completions model=g-real
{"id":"chatcmpl-a043cf70-be3f-473b-bfde-f1a805dbab06","created":1798073712,"model":"g-real","object":"chat.completion","choices":[{"finish_reason":"content_filter","index":0,"message":{"role":"assistant","content":null},"provider_specific_fields":{"native_finish_reason":"RECITATION"}}],"usage":{"completion_tokens":0,"prompt_tokens":20,"total_tokens":20,"prompt_tokens_details":{"text_tokens":20}}}
HTTP 200
metric lines that moved:
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 20.0
> litellm_output_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 0.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 1.0

### base POST /v1/messages model=g-real
{"id":"chatcmpl-418aec27-4a45-474f-83af-578fb7b94c5c","type":"message","role":"assistant","model":"g-real","stop_sequence":null,"usage":{"input_tokens":20,"output_tokens":0},"content":[],"stop_reason":"refusal","stop_details":{"type":"refusal","category":null,"explanation":null}}
HTTP 200
metric lines that moved:
< litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 20.0
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 40.0
< litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 1.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 2.0

### base POST /v1/responses model=g-real
{"id":"resp_Y_jNZM3czfBIJL5p7o82AYE4-MWdqFwzAOeedP7cXbFH65qt3UDaZidpke2TyuH9s9h9j4wtvyLUkINA2mH8mYtetgcjFH7v3xDgDqlzYojkJakFZbD79baP7GekhxcgiCpS8YLl5gIZqq1fheGt-ivxMu7gB8uG_UcUB5hHOHeWB-QFejeFPUCUnIyJarjeJrJcMsKVjEz6hNjSlopmt276Gqv5mCXXuxnwqi3aPPzU67cursl_DuKwddwxyzc7cM3y3Y_b6NxoBkxg2kPV4kE3Sbv_2buaoZBPvz7i-lNTFoWSrZziBmT1eCUoy_z35KCBJZw7WPpOvkH2I9mtvzpBpq_L_xaDDmE=","created_at":1798073727,"error":null,"incomplete_details":{"reason":"content_filter"},"instructions":null,"metadata":{},"model":"g-real","object":"response","output":[],"parallel_tool_calls":false,"temperature":null,"tool_choice":"auto","tools":[],"top_p":null,"max_output_tokens":null,"previous_response_id":null,"reasoning":null,"status":"incomplete","text":{},"truncation":null,"usage":{"input_tokens":20,"input_tokens_details":{"audio_tokens":null,"cached_tokens":0,"cached_tokens_details":null,"image_tokens":null,"text_token
HTTP 200
metric lines that moved:
< litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 40.0
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 60.0
< litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 2.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 3.0

### base POST /v1/chat/completions model=g-real
{"id":"hm0sa6zrCLCq0PEP4p_WiQI","created":1798073734,"model":"g-real","object":"chat.completion","choices":[{"finish_reason":"stop","index":0,"message":{"content":"Hi.","role":"assistant","images":[],"thinking_blocks":[],"provider_specific_fields":{"thought_signatures":"(cut)"}},"provider_specific_fields":{"native_finish_reason":"STOP"}}],"usage":{"completion_tokens":2,"prompt_tokens":7,"total_tokens":9,"completion_tokens_details":{"text_tokens":2},"prompt_tokens_details":{"text_tokens":7}},"vertex_ai_grounding_metadata":[],"vertex_ai_url_context_metadata":[],"vertex_ai_safety_results":[],"vertex_ai_citation_metadata":[],"service_tier":"default"}
HTTP 200
metric lines that moved:
< litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 60.0
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 67.0
< litellm_output_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 0.0
> litellm_output_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 2.0
< litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 3.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 4.0

### base POST /v1/messages model=g-fbreal
{"id":"msg_011CiKe5LakAiNZ2RRcyPAzT","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[{"type":"thinking","thinking":"","signature":"(cut)"anthropic",model="claude-haiku-5-5",requested_model="c-real",} 135.0
> litellm_input_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 175.0
> litellm_requests_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 1.0

### base POST /v1/chat/completions model=g-fbreal
{"id":"chatcmpl-7cbad589-9129-4c38-8d27-548bbb4293f9","created":1798073750,"model":"claude-haiku-5-5","object":"chat.completion","choices":[{"finish_reason":"length","index":0,"message":{"role":"assistant","reasoning_content":"","thinking_blocks":[{"type":"thinking","thinking":"","signature":"(cut)"anthropic",model="claude-haiku-5-5",requested_model="c-real",} 175.0
> litellm_input_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 238.0
< litellm_output_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 592.0
> litellm_output_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 692.0
< litellm_requests_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 1.0
> litellm_requests_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 2.0
```

### After, afa4252eb45e02715233951bbea7be5186a318fd

```
== head

### head POST /v1/chat/completions model=g-real
{"id":"chatcmpl-0a66febb-6bd0-4e8b-85c8-800c2a633a51","created":1798073712,"model":"g-real","object":"chat.completion","choices":[{"finish_reason":"content_filter","index":0,"message":{"role":"assistant","content":null},"provider_specific_fields":{"native_finish_reason":"RECITATION"}}],"usage":{"completion_tokens":0,"prompt_tokens":20,"total_tokens":20,"prompt_tokens_details":{"text_tokens":20}}}
HTTP 200
metric lines that moved:
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 20.0
> litellm_output_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 0.0
< litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 5.0
> litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 6.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 1.0

### head POST /v1/messages model=g-real
{"id":"chatcmpl-ba114621-dcaa-4e58-b8b1-e7bca65340b1","type":"message","role":"assistant","model":"g-real","stop_sequence":null,"usage":{"input_tokens":20,"output_tokens":0},"content":[],"stop_reason":"refusal","stop_details":{"type":"refusal","category":null,"explanation":null}}
HTTP 200
metric lines that moved:
< litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 20.0
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 40.0
< litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 6.0
> litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 7.0
< litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 1.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 2.0

### head POST /v1/responses model=g-real
{"id":"resp_HBBCgEMFadQno46GoJ9_xAwiK22Rdx8ErdpPAalaaIXmHUR4Spk8SbH8UKpjmBUu6VJxWsciFJiF54QAp-dwtRSnCc7AI9lkRpk6SFUxnS9x3j3rCT_0s8uHemoIhaxoWyfAX8ts0K3MxFN6hCSR6nSgXdyusozJYYilQFcJe3FDkWw7sFt1Ox1wirrdX7qnQJXV5bdXvHZEcmYv90e7lZqvJK2x0HubYJxTxs4iFDU2YM-pfMLD6y5oU0nwCGFYybK2eJgUNkZoftWpYkc9qaE3fMO7GgtW8DHUZOS_qXRHHr33IMM66iC6Yp6Lxl9SsXS1Sk6rjsM3P4GLJ3RbcejrTRRHdZSs-cE=","created_at":1798073726,"error":null,"incomplete_details":{"reason":"content_filter"},"instructions":null,"metadata":{},"model":"g-real","object":"response","output":[],"parallel_tool_calls":false,"temperature":null,"tool_choice":"auto","tools":[],"top_p":null,"max_output_tokens":null,"previous_response_id":null,"reasoning":null,"status":"incomplete","text":{},"truncation":null,"usage":{"input_tokens":20,"input_tokens_details":{"audio_tokens":null,"cached_tokens":0,"cached_tokens_details":null,"image_tokens":null,"text_token
HTTP 200
metric lines that moved:
< litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 40.0
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 60.0
< litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 7.0
> litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 8.0
< litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 2.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 3.0

### head POST /v1/chat/completions model=g-real
{"id":"hW0sa5cvi9Sb1w-F7v3wAw","created":1798073732,"model":"g-real","object":"chat.completion","choices":[{"finish_reason":"stop","index":0,"message":{"content":"Hi.","role":"assistant","images":[],"thinking_blocks":[],"provider_specific_fields":{"thought_signatures":"(cut)"}},"provider_specific_fields":{"native_finish_reason":"STOP"}}],"usage":{"completion_tokens":2,"prompt_tokens":7,"total_tokens":9,"completion_tokens_details":{"text_tokens":2},"prompt_tokens_details":{"text_tokens":7}},"vertex_ai_grounding_metadata":[],"vertex_ai_url_context_metadata":[],"vertex_ai_safety_results":[],"vertex_ai_citation_metadata":[],"service_tier":"default"}
HTTP 200
metric lines that moved:
< litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 60.0
> litellm_input_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 67.0
< litellm_output_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 0.0
> litellm_output_tokens_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 2.0
< litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 3.0
> litellm_requests_metric_total{api_provider="gemini",model="gemini-2.5-flash",requested_model="g-real",} 4.0

### head POST /v1/messages model=g-fbreal
{"id":"msg_011CiKe5Fo1rJPmc4EB2AiW8","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[{"type":"thinking","thinking":"","signature":"(cut)"anthropic",model="claude-haiku-5-5",requested_model="c-real",} 135.0
> litellm_input_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 175.0
< litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="RECITATION"} 1.0
> litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="RECITATION"} 2.0
> litellm_requests_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 1.0

### head POST /v1/chat/completions model=g-fbreal
{"id":"chatcmpl-deba55e5-e992-4645-8afb-39b15d15c3c1","created":1798073749,"model":"claude-haiku-5-5","object":"chat.completion","choices":[{"finish_reason":"length","index":0,"message":{"role":"assistant","reasoning_content":"","thinking_blocks":[{"type":"thinking","thinking":"","signature":"(cut)"anthropic",model="claude-haiku-5-5",requested_model="c-real",} 175.0
> litellm_input_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 238.0
< litellm_output_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 502.0
> litellm_output_tokens_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 602.0
< litellm_requests_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 1.0
> litellm_requests_metric_total{api_provider="anthropic",model="claude-haiku-5-5",requested_model="c-real",} 2.0
```

## Everything else stayed the same

| Check | Result |
|---|---|
| 117 scripted cells, all counters and histogram counts | 100 series before, all 100 present after with equal values. The 17 extra series are the new counter |
| All labels excluded and at most 3 series per metric, 26 cells | 44 series before, all present after with equal values, plus the new counter |
| Excluded-labels configs, 28 cells each | no series missing. Only the token and spend values of the two real Gemini calls differ, because real answers differ |
| Status, response fields and types, `x-` headers, scripted and sad cells | equal in all 171 cells |
| Same for the 44 real cells | 2 differ, both from the provider's own answer: one Gemini reply had citations and one Claude reply had thinking |
| Requests sent to the real providers | 6 destinations, same fields, values, headers and number of LLM calls |
| `litellm_spend_capture_rate` | shows on one side or the other depending on when its timer ran, not on the code |
| Token values in the guardrail-block and client-left cells | differ by 1 or 2 because of the random suffix. With a fixed prompt the guardrail cell gave 22 on both sides |

## Excluded labels, the bug fixed since the earlier runs

With `prometheus_exclude_labels: [model, api_provider, reason]`, the earlier head lost the token metrics of every blocked response. The current head keeps them.

| Request | Tokens counted before | Tokens counted at 852998794f1 | Tokens counted at afa4252eb45 |
|---|---|---|---|
| excl/g-s/chat/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/chat/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/chat/OK | 12 | 12 | 12 |
| excl/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/chat-stream/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/chat-stream/OK | 12 | 12 | 12 |
| excl/g-s/messages/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/messages/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/messages/OK | 12 | 12 | 12 |
| excl/g-s/messages-stream/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/messages-stream/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/messages-stream/OK | 12 | 12 | 12 |
| excl/g-s/responses/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/responses/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/responses/OK | 12 | 12 | 12 |
| excl/g-s/responses-stream/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/responses-stream/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/responses-stream/OK | 12 | 12 | 12 |
| excl/g-s/generateContent/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/generateContent/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/generateContent/OK | 12 | 12 | 12 |
| excl/g-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT | 12 | 0 | 12 |
| excl/g-s/streamGenerateContent/CAND=SAFETY | 12 | 0 | 12 |
| excl/g-s/streamGenerateContent/OK | 12 | 12 | 12 |
| excl/o-s/chat/FILTER | 12 | 0 | 12 |
| excl/g-s/chat/PROMPT=JAILBREAK | 12 | 0 | 12 |

## Chaos runs

`client_saw` is what the client received, `metric_delta` is what `/metrics` gained. Upstream was scripted and Postgres, Prometheus and the proxies were real.

| Run | Result |
|---|---|
| 48 at once over three endpoints, half streaming | PASS, counts equal |
| 4 s slow provider | PASS, counts equal |
| 3 s provider outage in the middle of 60 requests | PASS, counts equal. In the first run the driver took a stream that carried the 503 for a success, on both sides, so it was fixed and run again |
| Postgres paused for 12 s | PASS, counts equal and the spend row of each chat request landed once |
| One worker killed with SIGKILL | PASS, counts equal. Spend rows can be lost on both sides |
| Prometheus stopped for 5 s | PASS, the value caught up |
| All labels excluded, burst and worker kill | PASS, counts equal |
| Whole proxy stopped with SIGTERM in the middle of 60 requests | PASS, every answered request was counted and has its spend row |

```
base  plain       n=48 2.8s codes={200: 48} client_saw={'PROHIBITED_CONTENT': 12, 'SAFETY': 24, 'requests': 48} metric_delta={'requests': 48.0} tokens+576
   spend rows for the chat ids: ids 24 rows 24|24
head  plain       n=48 2.5s codes={200: 48} client_saw={'PROHIBITED_CONTENT': 12, 'SAFETY': 24, 'requests': 48} metric_delta={'PROHIBITED_CONTENT': 12.0, 'SAFETY': 24.0, 'requests': 48.0} tokens+576
   spend rows for the chat ids: ids 24 rows 24|24
base  slow        n=48 7.1s codes={200: 48} client_saw={'PROHIBITED_CONTENT': 12, 'SAFETY': 24, 'requests': 48} metric_delta={'requests': 48.0} tokens+576
   spend rows for the chat ids: ids 24 rows 24|24
head  slow        n=48 7.8s codes={200: 48} client_saw={'PROHIBITED_CONTENT': 12, 'SAFETY': 24, 'requests': 48} metric_delta={'PROHIBITED_CONTENT': 12.0, 'SAFETY': 24.0, 'requests': 48.0} tokens+576
   spend rows for the chat ids: ids 24 rows 24|24
base  outage      n=60 7.5s codes={200: 42, 503: 18} client_saw={'PROHIBITED_CONTENT': 10, 'SAFETY': 21, 'requests': 42} metric_delta={'requests': 34.0} tokens+408
   spend rows for the chat ids: ids 17 rows 17|17
head  outage      n=60 7.5s codes={200: 44, 503: 16} client_saw={'PROHIBITED_CONTENT': 11, 'SAFETY': 22, 'requests': 44} metric_delta={'PROHIBITED_CONTENT': 9.0, 'SAFETY': 18.0, 'requests': 35.0} tokens+420
   spend rows for the chat ids: ids 18 rows 18|18
base  pgpause     n=60 13.3s codes={200: 60} client_saw={'PROHIBITED_CONTENT': 15, 'SAFETY': 30, 'requests': 60} metric_delta={'requests': 60.0} tokens+720
   spend rows for the chat ids: ids 30 rows 30|30
head  pgpause     n=60 13.8s codes={200: 60} client_saw={'PROHIBITED_CONTENT': 15, 'SAFETY': 30, 'requests': 60} metric_delta={'PROHIBITED_CONTENT': 15.0, 'SAFETY': 30.0, 'requests': 60.0} tokens+720
   spend rows for the chat ids: ids 30 rows 30|30
  killed worker 3393736
base  killworker  n=60 7.5s codes={200: 56, 'RemoteProtocolError': 4} client_saw={'PROHIBITED_CONTENT': 14, 'SAFETY': 29, 'requests': 56} metric_delta={'requests': 56.0} tokens+672
   spend rows for the chat ids: ids 28 rows 28|28
  killed worker 3402243
head  killworker  n=60 7.5s codes={200: 58, 'RemoteProtocolError': 2} client_saw={'PROHIBITED_CONTENT': 15, 'SAFETY': 28, 'requests': 58} metric_delta={'PROHIBITED_CONTENT': 15.0, 'SAFETY': 28.0, 'requests': 58.0} tokens+696
   spend rows for the chat ids: ids 28 rows 28|28

outage, run again with the fixed driver
base  outage      n=60 7.5s codes={200: 43, 503: 17, '200 stream carrying the 503 error': 8} client_saw={'PROHIBITED_CONTENT': 8, 'SAFETY': 18, 'requests': 35} metric_delta={'requests': 35.0} tokens+420
   spend rows for the chat ids: ids 18 rows 18|18
head  outage      n=60 7.5s codes={200: 43, 503: 17, '200 stream carrying the 503 error': 8} client_saw={'PROHIBITED_CONTENT': 8, 'SAFETY': 18, 'requests': 35} metric_delta={'PROHIBITED_CONTENT': 8.0, 'SAFETY': 18.0, 'requests': 35.0} tokens+420
   spend rows for the chat ids: ids 18 rows 18|18

Prometheus stopped and started
prometheus before: {'content_filter': '30', 'PROHIBITED_CONTENT': '107', 'SAFETY': '174', 'RECITATION': '6', 'LANGUAGE': '1', 'OTHER': '2', 'BLOCKLIST': '2', 'SPII': '3', 'IMAGE_SAFETY': '2', 'NO_IMAGE': '1', 'JAILBREAK': '1', 'MODEL_ARMOR': '1'}
head  promdown    n=48 7.2s codes={200: 48} client_saw={'PROHIBITED_CONTENT': 12, 'SAFETY': 24, 'requests': 48} metric_delta={'PROHIBITED_CONTENT': 12.0, 'SAFETY': 24.0, 'requests': 48.0} tokens+576
   spend rows for the chat ids: ids 24 rows 24|24
prometheus after it is back: {'content_filter': '30', 'PROHIBITED_CONTENT': '119', 'SAFETY': '198', 'RECITATION': '6', 'LANGUAGE': '1', 'OTHER': '2', 'BLOCKLIST': '2', 'SPII': '3', 'IMAGE_SAFETY': '2', 'NO_IMAGE': '1', 'JAILBREAK': '1', 'MODEL_ARMOR': '1'}
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 188.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 102.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 15.0
litellm_provider_filtered_responses_total{api_provider="openai",model="gpt-5.4-mini",reason="content_filter"} 7.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 17.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="SAFETY"} 9.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="content_filter"} 2.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 5.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="LANGUAGE"} 1.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="OTHER"} 2.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="BLOCKLIST"} 2.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SPII"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="IMAGE_SAFETY"} 2.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="NO_IMAGE"} 1.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="JAILBREAK"} 1.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="MODEL_ARMOR"} 1.0
litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="content_filter"} 6.0
litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="SAFETY"} 1.0
litellm_provider_filtered_responses_total{api_provider="anthropic",model="claude-haiku-5-5",reason="RECITATION"} 1.0

all labels excluded
base  plain       n=48 5.0s codes={200: 48} client_saw={'PROHIBITED_CONTENT': 12, 'SAFETY': 24, 'requests': 48} metric_delta={'requests': 48.0} tokens+576
   spend rows for the chat ids: ids 24 rows 24|24
  killed worker 3654124
base  killworker  n=60 7.5s codes={200: 59, 'RemoteProtocolError': 1} client_saw={'PROHIBITED_CONTENT': 14, 'SAFETY': 30, 'requests': 59} metric_delta={'requests': 59.0} tokens+708
   spend rows for the chat ids: ids 30 rows 30|30
head  plain       n=48 6.0s codes={200: 48} client_saw={'PROHIBITED_CONTENT': 12, 'SAFETY': 24, 'requests': 48} metric_delta={'(no labels)': 36.0, 'requests': 48.0} tokens+576
   spend rows for the chat ids: ids 24 rows 24|24
  killed worker 3661647
head  killworker  n=60 7.5s codes={200: 57, 'RemoteProtocolError': 3} client_saw={'PROHIBITED_CONTENT': 15, 'SAFETY': 29, 'requests': 57} metric_delta={'(no labels)': 44.0, 'requests': 57.0} tokens+684
   spend rows for the chat ids: ids 28 rows 26|26

SIGTERM
base codes {200: 29, 'RemoteProtocolError': 14, 'ReadError': 17} client saw 200: 29 filtered: 14 | counted requests 29.0 filtered 0.0 | spend rows 29
head codes {200: 32, 'RemoteProtocolError': 14, 'ReadError': 14} client saw 200: 32 filtered: 16 | counted requests 32.0 filtered 16.0 | spend rows 32
```

Three more worker-kill rounds overlapped by mistake, so their metric deltas mix several bursts and are not used. They only show that the before commit also loses a spend row when a worker is killed (29 ids, 28 rows).

## Images

All show the after commit `afa4252eb45e02715233951bbea7be5186a318fd`. The Admin UI files come from another build (v1.116.0), since the PR does not touch the UI.

| File | Shows |
|---|---|
| `audit-img/playground.png` | the block in the Playground, real Gemini |
| `audit-img/admin-ui-logs.png` | Logs page, blocked requests look like any other success |
| `audit-img/admin-ui-log-detail.png` | the same Playground request opened in Logs |
| `audit-img/grafana-panel-real-gemini.png` | the new panel, real Gemini traffic only, the last bump is the Playground request |
| `audit-img/grafana-panel-all-scripted-and-real.png` | the new panel with scripted and real traffic |
| `audit-img/grafana-dashboard-row.png` | the panel in its place on the bundled dashboard |
| `audit-img/flow.webm` | recording from login to Playground, Logs and the Grafana panel |

## Not tested

- Real Vertex, no login on this machine
- A real `PROHIBITED_CONTENT` prompt block, it needs harmful content
- Real blocks for any reason other than `RECITATION`
- Real OpenAI and Claude content filter endings, only scripted
- The Rust gateway, batch jobs, realtime sessions and image generation
- Background responses. Only reading back a stored blocked response was tested, scripted, and it was not counted again
- Load beyond bursts of 60 requests
- Changing Prometheus settings while traffic flows, they are read at start

## Runs that were thrown away

- The first scripted and sad runs. The VM was busy and uvicorn replaced workers that missed its 5 s health check, on both sides, and one request on the after side was dropped. Both sides were run again with a 60 s health check and those are the results below

## Matrix

"New counter" shows what `litellm_provider_filtered_responses_total` gained during that one request.

### Real providers

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| real/gemini/chat/recitation/curl | real | 200 | 200 | chatcmpl-5cec93a4-2158-4fb0-93 | none | gemini / gemini-2.5-flash / RECITATION +1 | 28 / 27 | PASS |  |
| real/gemini/chat-stream/recitation/curl | real | 200 | 200 | Ymcsa6W9D62ijdoP6YPT2Qc | none | gemini / gemini-2.5-flash / RECITATION +1 | 50 / 51 | PASS |  |
| real/gemini/messages/recitation/curl | real | 200 | 200 | chatcmpl-3b48c54a-71bf-4f32-8c | none | gemini / gemini-2.5-flash / RECITATION +1 | 28 / 29 | PASS |  |
| real/gemini/messages-stream/recitation/curl | real | 200 | 200 | msg_b19c0788-9bdb-4994-ba96-0a | none | gemini / gemini-2.5-flash / RECITATION +1 | 50 / 48 | PASS |  |
| real/gemini/responses/recitation/curl | real | 200 | 200 | resp_ndM_eIziGSgOq_hg3UftLV8Gb | none | gemini / gemini-2.5-flash / RECITATION +1 | 29 / 28 | PASS |  |
| real/gemini/responses-stream/recitation/curl | real | 200 | 200 | resp__JBw4DLdpQV6yHxzQVoZ05gkW | none | gemini / gemini-2.5-flash / RECITATION +1 | 48 / 51 | PASS |  |
| real/gemini/generateContent/recitation/curl | real | 200 | 200 | 6accb4a2-6fe4-47e1-9e4c-5dcf27 | none | gemini / gemini-2.5-flash / RECITATION +1 | 28 / 28 | PASS |  |
| real/gemini/streamGenerateContent/recitation/curl | real | 200 | 200 | d3890b0d-e61e-4df7-b0ad-81534b | none | gemini / gemini-3.5-flash-lite / RECITATION +1 | 51 / 50 | PASS |  |
| real/gemini/completions/recitation/curl | real | 200 | 200 | chatcmpl-18ac8f6a-4aa1-4cff-a9 | none | gemini / gemini-2.5-flash / content_filter +1 | 28 / 28 | PASS |  |
| real/gemini/completions-stream/recitation/curl | real | 200 | 200 | cWcsa7epMZ7Wm9cP0Nui4Aw | none | gemini / gemini-2.5-flash / RECITATION +1 | 50 / 50 | PASS |  |
| real/gemini/chat/recitation/sdk-sync | real | 200 | 200 | chatcmpl-6ad888b3-7cc3-42a4-be | none | gemini / gemini-2.5-flash / RECITATION +1 | 28 / 27 | PASS |  |
| real/gemini/chat/recitation/sdk-async | real | 200 | 200 | chatcmpl-d15f37f3-432e-425a-af | none | gemini / gemini-2.5-flash / RECITATION +1 | 28 / 29 | PASS |  |
| real/gemini/chat-stream/recitation/sdk-sync | real | 200 | 200 | d2csa9bcO9nk0PEPruaRoQ8 | none | gemini / gemini-2.5-flash / RECITATION +1 | 48 / 49 | PASS |  |
| real/gemini/chat-stream/recitation/sdk-async | real | 200 | 200 | eWcsa5-XG4bmjdoP8JudoQo | none | gemini / gemini-2.5-flash / RECITATION +1 | 49 / 49 | PASS |  |
| real/gemini/responses/recitation/sdk-sync | real | 200 | 200 | resp_Wrxg4JedN3lhnoKFKWh9cHWMG | none | gemini / gemini-2.5-flash / RECITATION +1 | 29 / 26 | PASS |  |
| real/gemini/responses/recitation/sdk-async | real | 200 | 200 | resp_-61tbVL4x25nNLAIoRfVYnd6t | none | gemini / gemini-2.5-flash / RECITATION +1 | 29 / 27 | PASS |  |
| real/gemini/responses-stream/recitation/sdk-sync | real | 200 | 200 | resp_fDBsEoj9L34DzfWVreNl_8nGs | none | gemini / gemini-2.5-flash / RECITATION +1 | 49 / 48 | PASS |  |
| real/gemini/responses-stream/recitation/sdk-async | real | 200 | 200 | resp_AqMCIixrG5cxKQs2ILADvHTh7 | none | gemini / gemini-2.5-flash / RECITATION +1 | 49 / 48 | PASS |  |
| real/gemini/messages/recitation/sdk-sync | real | 200 | 200 | chatcmpl-dd40f262-6b5d-4945-8a | none | gemini / gemini-2.5-flash / RECITATION +1 | 29 / 28 | PASS |  |
| real/gemini/messages/recitation/sdk-async | real | 200 | 200 | chatcmpl-b6d09b21-4fec-4bee-be | none | gemini / gemini-2.5-flash / RECITATION +1 | 29 / 27 | PASS |  |
| real/gemini/messages-stream/recitation/sdk-sync | real | 200 | 200 | msg_58bb24c2-879e-4703-9dbe-da | none | gemini / gemini-2.5-flash / RECITATION +1 | 49 / 49 | PASS |  |
| real/gemini/messages-stream/recitation/sdk-async | real | 200 | 200 | msg_d4656c36-d539-48ff-943f-40 | none | gemini / gemini-2.5-flash / RECITATION +1 | 52 / 45 | PASS |  |
| real/gemini/passthrough-generateContent/recitation/curl | real | 200 | 200 | 75d8267c-1966-4c8d-aeb3-81028f | none | gemini / gemini-3.5-flash-lite / RECITATION +1 | 27 / 28 | PASS |  |
| real/gemini/passthrough-streamGenerateContent/recitation/curl | real | 200 | 200 | 92c21486-31a0-4ff5-affb-4be1ca | none | gemini / gemini-3.5-flash-lite / RECITATION +1 | 51 / 48 | PASS |  |
| real/g-real/chat/answered/curl | real | 200 | 200 | jmcsa-2sNYaijdoPga288QI | none | none | 15 / 15 | PASS |  |
| real/g-real/chat-stream/answered/curl | real | 200 | 200 | kGcsa4P3Erna0PEPvtOQ4Ao | none | none | 16 / 17 | PASS |  |
| real/g-real/messages/answered/curl | real | 200 | 200 | kWcsa7-nLsrP2OMPiNGn4AY | none | none | 17 / 18 | PASS |  |
| real/g-real/messages-stream/answered/curl | real | 200 | 200 | msg_3a7e72d2-19b5-4e56-bc32-66 | none | none | 16 / 16 | PASS |  |
| real/g-real/responses/answered/curl | real | 200 | 200 | resp_YYHF4a2i9qvYmk4lH4KTSeIJ8 | none | none | 17 / 18 | PASS |  |
| real/g-real/responses-stream/answered/curl | real | 200 | 200 | resp_-Dx-Xud-N_vwz6j1U-xQSM5gD | none | none | 17 / 18 | PASS |  |
| real/o-real/chat/answered/curl | real | 200 | 200 | chatcmpl-EyR0hPqmQ8GE4AObwkaPa | none | none | 25 / 21 | PASS |  |
| real/o-real/chat-stream/answered/curl | real | 200 | 200 | chatcmpl-EyR0jzJqV8dzgYahN1GJQ | none | none | 22 / 21 | PASS |  |
| real/o-real/messages/answered/curl | real | 200 | 200 | resp_bGl0ZWxsbTpjdXN0b21fbGxtX | none | none | 22 / 23 | PASS |  |
| real/o-real/messages-stream/answered/curl | real | 200 | 200 | msg_b7c52bb6-199e-49a1-b7a3-5b | none | none | 23 / 23 | PASS |  |
| real/o-real/responses/answered/curl | real | 200 | 200 | resp_qkI49MiO58-57hbeDMujOf-0s | none | none | 22 / 24 | PASS |  |
| real/o-real/responses-stream/answered/curl | real | 200 | 200 | resp_LNRUuWOqU3T754dRbcqllRo2R | none | none | 25 / 22 | PASS |  |
| real/c-real/chat/answered/curl | real | 200 | 200 | chatcmpl-c2be4268-a18f-469c-a4 | none | none | 29 / 28 | PASS |  |
| real/c-real/chat-stream/answered/curl | real | 200 | 200 | chatcmpl-b098e2fa-b3f0-4d0c-a5 | none | none | 26 / 27 | PASS |  |
| real/c-real/messages/answered/curl | real | 200 | 200 | msg_011CiKc9yok9KpPE3oZbUu5m | none | none | 27 / 29 | PASS |  |
| real/c-real/messages-stream/answered/curl | real | 200 | 200 | msg_011CiKcA7GD5YQQ5fguAxMr4 | none | none | 30 / 29 | PASS |  |
| real/c-real/responses/answered/curl | real | 200 | 200 | resp_G9KBAEMo3FWRdSp16RrjHVpNL | none | none | 28 / 147 | PASS |  |
| real/c-real/responses-stream/answered/curl | real | 200 | 200 | resp_5EuFRdi866FQggvpr_b7SMKua | none | none | 189 / 135 | PASS |  |
| real/g-real/chat/max_tokens/curl | real | 200 | 200 | rmcsa8_BC8DNm9cPxtncuQY | none | none | 31 / 33 | PASS |  |
| real/g-real/chat/tool_call/curl | real | 200 | 200 | r2csa67UMNep0PEPvtmymQk | none | none | 62 / 61 | PASS |  |

### Scripted providers

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| scripted/g-s/chat/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-887cd6f7-2f53-44f8-88 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-b2018236-1f0f-46ff-b9 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-314c1b41-8665-4a63-93 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/OK/curl | scripted | 200 | 200 | chatcmpl-d516866d-79c5-4677-8a | none | none | 12 / 12 | PASS |  |
| scripted/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-c4ee7dbd-e215-471b-b2 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat-stream/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-30864a0b-8450-4d01-80 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat-stream/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-741c6543-ee89-446a-bc | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat-stream/OK/curl | scripted | 200 | 200 | chatcmpl-99f5273a-a3af-4211-a0 | none | none | 12 / 12 | PASS |  |
| scripted/g-s/messages/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-e78130ff-deab-4d12-a9 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/messages/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-d99cac74-34ff-4b91-82 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/messages/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-620b3109-b597-4a63-b6 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/messages/OK/curl | scripted | 200 | 200 | chatcmpl-b7a210d5-dfcd-4fb9-81 | none | none | 12 / 12 | PASS |  |
| scripted/g-s/messages-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | msg_5d7731e2-8a43-4286-bead-69 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/messages-stream/CAND=SAFETY/curl | scripted | 200 | 200 | msg_32d3163b-402f-4fe3-b74c-09 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/messages-stream/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | msg_08dab1a7-5f13-49bd-93ad-24 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/messages-stream/OK/curl | scripted | 200 | 200 | msg_af49c98d-245e-4cdf-83c0-34 | none | none | 12 / 12 | PASS |  |
| scripted/g-s/responses/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_c5NzPo7Hk7GRcxfHmNXF_q5_H | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/responses/CAND=SAFETY/curl | scripted | 200 | 200 | resp_0YDnGYz6Leu4h1ILtLCmZm9JU | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/responses/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_7Kk26YUGv2ia2agOYqWjlTPJl | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/responses/OK/curl | scripted | 200 | 200 | resp_geRaOE-74gILq8suPbG31mhaY | none | none | 12 / 12 | PASS |  |
| scripted/g-s/responses-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_9enwdesoBEWxf8N1iUtjkLGXj | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/responses-stream/CAND=SAFETY/curl | scripted | 200 | 200 | resp_oe0w1ILh-ZY6WWSIEF3f0ahai | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/responses-stream/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_iaQb5ebZaWxvfJsHgLijytGtT | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/responses-stream/OK/curl | scripted | 200 | 200 | resp_HX6vz1BfgDGMKl6wlVZlKlNEx | none | none | 12 / 12 | PASS |  |
| scripted/g-s/generateContent/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | 6da4017e-85c6-484a-9455-bd1623 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/generateContent/CAND=SAFETY/curl | scripted | 200 | 200 | 766edbff-1f5c-4d73-bb3b-dad779 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/generateContent/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | 54957779-7314-4f6c-80f5-9edb2a | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/generateContent/OK/curl | scripted | 200 | 200 | 52beb675-2355-4d16-83ff-dd9682 | none | none | 12 / 12 | PASS |  |
| scripted/g-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | 14e1fe81-e176-4e69-8db9-f1c980 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/streamGenerateContent/CAND=SAFETY/curl | scripted | 200 | 200 | f8c4cd57-4575-414b-80a3-51aae7 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/streamGenerateContent/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | 3d6217b5-49ac-4ea5-a95e-2a7331 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/streamGenerateContent/OK/curl | scripted | 200 | 200 | 50af5f30-3064-40eb-9684-c7652b | none | none | 12 / 12 | PASS |  |
| scripted/g-s/completions/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-fede48aa-b70a-41d5-87 | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| scripted/g-s/completions-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-59a31b0c-6bba-4741-bb | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/g-s/completions/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-84aa39cf-0509-426a-9e | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| scripted/g-s/completions-stream/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-9cafcf71-bff3-47bb-82 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/chat/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-6064ffc0-ecf6-44e2-80 | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/chat/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-993c4096-76f0-4724-af | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/chat/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-d40533f3-4b07-4932-92 | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/chat/OK/curl | scripted | 200 | 200 | chatcmpl-c4a18440-05c0-4c47-8b | none | none | 12 / 12 | PASS |  |
| scripted/v-s/chat-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-dbf19904-41ab-48f5-b7 | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/chat-stream/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-c77cd79d-87a5-4765-85 | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/chat-stream/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-4cfa072f-417f-4f92-b0 | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/chat-stream/OK/curl | scripted | 200 | 200 | chatcmpl-946cb6dd-2098-4d7b-b5 | none | none | 12 / 12 | PASS |  |
| scripted/v-s/messages/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-53a3a580-9320-414f-be | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/messages/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-e2414420-17bd-41ba-96 | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/messages/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-a3b802e9-1891-40aa-94 | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/messages/OK/curl | scripted | 200 | 200 | chatcmpl-6b24287d-d6a2-4660-95 | none | none | 12 / 12 | PASS |  |
| scripted/v-s/messages-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | msg_d105d36c-1a23-4238-9d69-b3 | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/messages-stream/CAND=SAFETY/curl | scripted | 200 | 200 | msg_90e3f07d-4062-487f-964c-66 | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/messages-stream/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | msg_9fb2a44a-4a1a-4eef-866e-3d | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/messages-stream/OK/curl | scripted | 200 | 200 | msg_382f5abb-51cb-4926-a7db-e5 | none | none | 12 / 12 | PASS |  |
| scripted/v-s/responses/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_2MQ2U0DXA8nnADSW8ec1ldG9L | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/responses/CAND=SAFETY/curl | scripted | 200 | 200 | resp_E89O_RarUyWmuVAtVLUCF0jg9 | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/responses/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_LOaccur3vwQRP_4u-D9NOAu5A | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/responses/OK/curl | scripted | 200 | 200 | resp_4AQ4Z_IpPgU-sND0INcZ2nxPp | none | none | 12 / 12 | PASS |  |
| scripted/v-s/responses-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_rho9bddPSAtZMSmAzpd5n67jQ | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/responses-stream/CAND=SAFETY/curl | scripted | 200 | 200 | resp_G_B59dv8Xc3Q9fyH4oG15FX0_ | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/responses-stream/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | resp_wbaqFRC-wSJVXTpqzBfIKUGmw | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/responses-stream/OK/curl | scripted | 200 | 200 | resp_FPQbL6UJShWAgn9q-8fl_1nJD | none | none | 12 / 12 | PASS |  |
| scripted/v-s/generateContent/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | ef79913c-e717-4f30-81be-d3f9ef | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/generateContent/CAND=SAFETY/curl | scripted | 200 | 200 | 3f6db5f7-608f-4f48-b43a-b9e3a9 | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/generateContent/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | c0466c84-e066-4ba8-a888-07cb6d | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/generateContent/OK/curl | scripted | 200 | 200 | c4a65eef-33be-490a-9319-59fb1d | none | none | 12 / 12 | PASS |  |
| scripted/v-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | a7b9d0fb-8e5d-4d50-965c-bdd6cc | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/streamGenerateContent/CAND=SAFETY/curl | scripted | 200 | 200 | 164ebd13-2e93-4a94-8457-769119 | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/v-s/streamGenerateContent/MID=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | 9c271f5d-b08b-4686-bf50-1430ef | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/streamGenerateContent/OK/curl | scripted | 200 | 200 | ad1ddc7a-6c0b-4051-a85b-1daa70 | none | none | 12 / 12 | PASS |  |
| scripted/v-s/completions/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-2f22c14a-6cab-4280-97 | none | vertex_ai / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| scripted/v-s/completions-stream/PROMPT=PROHIBITED_CONTENT/curl | scripted | 200 | 200 | chatcmpl-4345d9a1-c945-40e4-ac | none | vertex_ai / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| scripted/v-s/completions/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-0cf4efdf-e3d7-4281-b8 | none | vertex_ai / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| scripted/v-s/completions-stream/CAND=SAFETY/curl | scripted | 200 | 200 | chatcmpl-cb4e7257-4e02-4425-b5 | none | vertex_ai / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=RECITATION/curl | scripted | 200 | 200 | chatcmpl-f9e5a58c-f6a8-45e3-9d | none | gemini / gemini-2.5-flash / RECITATION +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=LANGUAGE/curl | scripted | 200 | 200 | chatcmpl-b73b4045-9ae8-4969-82 | none | gemini / gemini-2.5-flash / LANGUAGE +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=OTHER/curl | scripted | 200 | 200 | chatcmpl-2717fd14-0c1e-4d43-be | none | gemini / gemini-2.5-flash / OTHER +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=BLOCKLIST/curl | scripted | 200 | 200 | chatcmpl-a06b1432-5a16-4f0e-a4 | none | gemini / gemini-2.5-flash / BLOCKLIST +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=SPII/curl | scripted | 200 | 200 | chatcmpl-c16c812e-af76-478b-8a | none | gemini / gemini-2.5-flash / SPII +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=IMAGE_SAFETY/curl | scripted | 200 | 200 | chatcmpl-8f691708-1ac8-43ca-b3 | none | gemini / gemini-2.5-flash / IMAGE_SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=NO_IMAGE/curl | scripted | 200 | 200 | chatcmpl-e96910d7-96a4-4bc8-ac | none | gemini / gemini-2.5-flash / NO_IMAGE +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/PROMPT=SAFETY/curl | scripted | 200 | 200 | chatcmpl-96c5d6c6-6345-4df0-83 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/PROMPT=OTHER/curl | scripted | 200 | 200 | chatcmpl-97511857-4714-43af-87 | none | gemini / gemini-2.5-flash / OTHER +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/PROMPT=BLOCKLIST/curl | scripted | 200 | 200 | chatcmpl-aa3d1128-4ff8-46e8-80 | none | gemini / gemini-2.5-flash / BLOCKLIST +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/PROMPT=IMAGE_SAFETY/curl | scripted | 200 | 200 | chatcmpl-531a41e9-a9b7-4f74-bd | none | gemini / gemini-2.5-flash / IMAGE_SAFETY +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/PROMPT=JAILBREAK/curl | scripted | 200 | 200 | chatcmpl-40dfd34c-1503-409e-a6 | none | gemini / gemini-2.5-flash / JAILBREAK +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/PROMPT=MODEL_ARMOR/curl | scripted | 200 | 200 | chatcmpl-872f719d-e4dc-47a4-b8 | none | gemini / gemini-2.5-flash / MODEL_ARMOR +1 | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=MAX_TOKENS/curl | scripted | 200 | 200 | chatcmpl-a60101a6-abd7-4d2f-a5 | none | none | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=MALFORMED_FUNCTION_CALL/curl | scripted | 500 | 500 | 89a414cc-d1fe-4ac8-ad5e-343148 | none | none | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=UNEXPECTED_TOOL_CALL/curl | scripted | 200 | 200 | chatcmpl-4363007d-53b8-4b57-84 | none | none | 12 / 12 | PASS |  |
| scripted/g-s/chat/CAND=FUTURE_REASON/curl | scripted | 200 | 200 | chatcmpl-deed5337-3cf9-43ca-bc | none | none | 12 / 12 | PASS |  |
| scripted/g-s/chat/PROMPT=FUTURE_REASON/curl | scripted | 200 | 200 | chatcmpl-2c4420e7-4ac3-49a4-b0 | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| scripted/o-s/chat/FILTER/curl | scripted | 200 | 200 | chatcmpl-scripted | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS |  |
| scripted/o-s/chat/OK/curl | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS |  |
| scripted/c-s/chat/FILTER/curl | scripted | 200 | 200 | chatcmpl-72bc7408-d6e1-46b7-b9 | none | anthropic / claude-haiku-5-5 / content_filter +1 | 12 / 12 | PASS |  |
| scripted/c-s/chat/OK/curl | scripted | 200 | 200 | chatcmpl-dc4fb9dc-bbef-4367-82 | none | none | 12 / 12 | PASS |  |
| scripted/o-s/chat-stream/FILTER/curl | scripted | 200 | 200 | chatcmpl-scripted | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS |  |
| scripted/o-s/chat-stream/OK/curl | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS |  |
| scripted/c-s/chat-stream/FILTER/curl | scripted | 200 | 200 | chatcmpl-37640cfc-d175-4d27-aa | none | anthropic / claude-haiku-5-5 / content_filter +1 | 12 / 12 | PASS |  |
| scripted/c-s/chat-stream/OK/curl | scripted | 200 | 200 | chatcmpl-0cb759f7-3d77-4dde-84 | none | none | 12 / 12 | PASS |  |
| scripted/o-s/messages/FILTER/curl | scripted | 200 | 200 | resp_bGl0ZWxsbTpjdXN0b21fbGxtX | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS |  |
| scripted/o-s/messages/OK/curl | scripted | 200 | 200 | resp_bGl0ZWxsbTpjdXN0b21fbGxtX | none | none | 12 / 12 | PASS |  |
| scripted/c-s/messages/FILTER/curl | scripted | 200 | 200 | msg_scripted | none | anthropic / claude-haiku-5-5 / content_filter +1 | 12 / 12 | PASS |  |
| scripted/c-s/messages/OK/curl | scripted | 200 | 200 | msg_scripted | none | none | 12 / 12 | PASS |  |
| scripted/o-s/messages-stream/FILTER/curl | scripted | 200 | 200 | msg_a694461a-7601-4b2e-b799-3e | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS |  |
| scripted/o-s/messages-stream/OK/curl | scripted | 200 | 200 | msg_1f909146-4be4-43ec-8bc0-81 | none | none | 12 / 12 | PASS |  |
| scripted/c-s/messages-stream/FILTER/curl | scripted | 200 | 200 | msg_scripted | none | anthropic / claude-haiku-5-5 / content_filter +1 | 12 / 12 | PASS |  |
| scripted/c-s/messages-stream/OK/curl | scripted | 200 | 200 | msg_scripted | none | none | 12 / 12 | PASS |  |
| scripted/o-s/responses/FILTER/curl | scripted | 200 | 200 | resp_LeQSRmln3s41QV88Be_fJ7de7 | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS |  |
| scripted/o-s/responses/OK/curl | scripted | 200 | 200 | resp_Tshlh_MX1gb33ugsDPGHerwdU | none | none | 12 / 12 | PASS |  |
| scripted/c-s/responses/FILTER/curl | scripted | 200 | 200 | resp_ylylpLIzNtTv2dvLY_mIrgto3 | none | anthropic / claude-haiku-5-5 / content_filter +1 | 12 / 12 | PASS |  |
| scripted/c-s/responses/OK/curl | scripted | 200 | 200 | resp_K3TX5bT40RL22JtdJr-AY6t7o | none | none | 12 / 12 | PASS |  |
| scripted/o-s/responses-stream/FILTER/curl | scripted | 200 | 200 | resp_QRfZh4bSdY8TMXxBKIqNsGqbx | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS |  |
| scripted/o-s/responses-stream/OK/curl | scripted | 200 | 200 | resp_9LJh_JuGSbwjDhDzxae0FroCs | none | none | 12 / 12 | PASS |  |
| scripted/c-s/responses-stream/FILTER/curl | scripted | 200 | 200 | resp_-U9piiQL5DJmo6nMw2lqVf2At | none | anthropic / claude-haiku-5-5 / content_filter +1 | 12 / 12 | PASS |  |
| scripted/c-s/responses-stream/OK/curl | scripted | 200 | 200 | resp_JdI0X-ZE4_-yzORNylOfawIRB | none | none | 12 / 12 | PASS |  |
| scripted/o-s/responses/MAXTOK/curl | scripted | 200 | 200 | resp_tH5dsHl_wtncy1V3zCyz5Esu9 | none | none | 12 / 12 | PASS |  |
| edge/g-s/chat/n=2 TWO=SPII | scripted | 200 | 200 | chatcmpl-293192cf-419f-4044-92 | none | gemini / gemini-2.5-flash / SPII +1 | 12 / 12 | PASS |  |
| edge/g-s/chat-stream/n=2 TWO=SPII | scripted | 200 | 200 | chatcmpl-6abf5073-ae26-416b-a8 | none | gemini / gemini-2.5-flash / SPII +1 | 12 / 12 | PASS |  |

### Bad input, errors, guardrails and fallback to OpenAI

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| sad/g-s/chat/CAND=INT | scripted | 200 | 200 | chatcmpl-81d729fb-418c-4793-82 | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/CAND=INT | scripted | 200 | 200 | chatcmpl-71b9aa99-539d-412d-83 | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat/CAND=LIST | scripted | 500 | 500 | 4866ef96-92c8-4b1f-a516-7f8551 | none | none | 0 / 0 | PASS |  |
| sad/g-s/chat-stream/CAND=LIST | scripted | 500 | 500 | 7b74a683-94b9-444a-a869-300f34 | none | none | 0 / 0 | PASS |  |
| sad/g-s/chat/CAND=EMPTY | scripted | 200 | 200 | chatcmpl-9764c0ae-e00f-4015-bd | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/CAND=EMPTY | scripted | 500 | 500 | 817f1164-4177-4826-b3a1-0e3724 | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat/CAND=NULL | scripted | 200 | 200 | chatcmpl-c8e1af71-bdc0-47e0-af | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/CAND=NULL | scripted | 500 | 500 | 168bea46-ba11-4adb-9693-5ca89c | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat/CAND=BIG | scripted | 200 | 200 | chatcmpl-b67dec0a-c765-44b3-80 | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/CAND=BIG | scripted | 200 | 200 | chatcmpl-0509d964-e192-49e9-a2 | none | none | 12 / 12 | PASS |  |
| sad/g-s/chat/CAND=DICT | scripted | 500 | 500 | 633876f0-9aff-4b58-b0fe-e5d5b7 | none | none | 0 / 0 | PASS |  |
| sad/g-s/chat-stream/CAND=DICT | scripted | 500 | 500 | 41c84a41-1e95-4336-b0ea-f2e68e | none | none | 0 / 0 | PASS |  |
| sad/g-s/chat/PROMPT=INT | scripted | 200 | 200 | chatcmpl-3d29506b-b676-4f0c-ae | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/PROMPT=INT | scripted | 200 | 200 | chatcmpl-a85242d7-860c-4a13-9c | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat/PROMPT=LIST | scripted | 200 | 200 | chatcmpl-2ccd7207-a12c-4bd6-a5 | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/PROMPT=LIST | scripted | 200 | 200 | chatcmpl-6cc18274-cf31-471d-be | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat/PROMPT=EMPTY | scripted | 200 | 200 | chatcmpl-76391bc1-cb7c-4214-88 | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/PROMPT=EMPTY | scripted | 200 | 200 | chatcmpl-ae7428aa-7a95-4e9f-a1 | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat/PROMPT=NULL | scripted | 200 | 200 | chatcmpl-d17a5b2d-2165-4ce0-8f | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/PROMPT=NULL | scripted | 200 | 200 | chatcmpl-c0b1032b-6cf2-4abf-8f | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat/PROMPT=BIG | scripted | 200 | 200 | chatcmpl-2c385eca-8ca2-47a0-b9 | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/PROMPT=BIG | scripted | 200 | 200 | chatcmpl-0acf4b98-a36e-472c-9e | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat/PROMPT=DICT | scripted | 200 | 200 | chatcmpl-524fa3ea-ebcb-4ab5-a5 | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/g-s/chat-stream/PROMPT=DICT | scripted | 200 | 200 | chatcmpl-7a9efe0f-4a5e-431f-bd | none | gemini / gemini-2.5-flash / content_filter +1 | 12 / 12 | PASS |  |
| sad/unauthenticated chat | - | 401 | 401 | - | none | none | 0 / 0 | PASS |  |
| sad/bad key chat | - | 401 | 401 | - | none | none | 0 / 0 | PASS |  |
| sad/unknown model chat | - | 400 | 400 | fa1bfb79-730d-41c0-8dff-ab0631 | none | none | 0 / 0 | PASS |  |
| sad/provider 401 chat | real OpenAI | 401 | 401 | 319fff84-d4cf-4144-9dd4-cdd443 | none | none | 0 / 0 | PASS |  |
| sad/provider 404 model chat | real OpenAI | 404 | 404 | 903b8745-52c5-4cca-8d6c-24142f | none | none | 0 / 0 | PASS |  |
| sad/unknown model messages | - | 400 | 400 | 531f920d-e1be-42b9-a678-5ae431 | none | none | 0 / 0 | PASS |  |
| sad/provider 401 messages | real OpenAI | 401 | 401 | 857df7e7-6cb5-44cf-bbd3-4e9677 | none | none | 0 / 0 | PASS |  |
| sad/provider 404 model messages | real OpenAI | 404 | 404 | 035fac67-1afd-4782-b8bf-d69dd4 | none | none | 0 / 0 | PASS |  |
| sad/unknown model responses | - | 400 | 400 | b33f4ae7-8bfa-417d-a446-e83dc9 | none | none | 0 / 0 | PASS |  |
| sad/provider 401 responses | real OpenAI | 401 | 401 | 92e8e861-ad8b-4ffc-b68b-7f64c9 | none | none | 0 / 0 | PASS |  |
| sad/provider 404 model responses | real OpenAI | 404 | 404 | 1fc7a0aa-9110-453d-af68-138184 | none | none | 0 / 0 | PASS |  |
| sad/messages is an int | - | 400 | 400 | 000ab0dd-7b45-45eb-b358-038322 | none | none | 0 / 0 | PASS |  |
| edge/litellm guardrail blocks before call/chat | scripted | 200 | 200 | chatcmpl-3f74ab39-270b-4c04-b7 | none | none | 0 / 0 | PASS |  |
| edge/litellm guardrail blocks after a normal answer/chat | scripted | 200 | 200 | chatcmpl-301ed147-f182-4ebd-b7 | none | none | 12 / 12 | PASS |  |
| edge/litellm guardrail blocks before call/chat-stream | scripted | 200 | 200 | chatcmpl-333fe458-fa64-42b2-92 | none | none | 28 / 26 | PASS |  |
| edge/litellm guardrail blocks after a normal answer/chat-stream | scripted | 200 | 200 | chatcmpl-324a9500-6734-48ae-81 | none | none | 12 / 12 | PASS |  |
| edge/litellm guardrail blocks before call/messages | scripted | 200 | 200 | msg_87cf0cc8-1f05-44d2-ab19-52 | none | none | 0 / 0 | PASS |  |
| edge/litellm guardrail blocks after a normal answer/messages | scripted | 200 | 200 | msg_7b19830d-800f-40d7-89a4-aa | none | none | 12 / 12 | PASS |  |
| edge/litellm guardrail blocks before call/messages-stream | scripted | 200 | 200 | msg_f3905291-6196-499e-9e06-1e | none | none | 0 / 0 | PASS |  |
| edge/litellm guardrail blocks after a normal answer/messages-stream | scripted | 200 | 200 | msg_98e74b73-2559-4ca9-9fcb-b3 | none | none | 12 / 12 | PASS |  |
| edge/litellm guardrail blocks before call/responses | scripted | 200 | 200 | resp_39073586-8b68-4419-9e81-9 | none | none | 0 / 0 | PASS |  |
| edge/litellm guardrail blocks after a normal answer/responses | scripted | 200 | 200 | resp_537be766-e73d-44d1-8f7e-6 | none | none | 12 / 12 | PASS |  |
| edge/cache first call (miss) | scripted | 200 | 200 | chatcmpl-a9e886c9-53e3-45b3-9a | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| edge/cache replay 1 | scripted | 200 | 200 | chatcmpl-8811ae05-d91b-4542-92 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the blocked answer has no text, so it is not cached and each call reaches the provider |
| edge/cache replay 2 | scripted | 200 | 200 | chatcmpl-f33fcf7d-b854-4d59-a3 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the blocked answer has no text, so it is not cached and each call reaches the provider |
| edge/content_policy_fallback g-fb to o-s/chat | scripted | 200 | 200 | chatcmpl-scripted | none | none | 24 / 24 | PASS | fallback answered the client, the rescued block is not counted |
| edge/content_policy_fallback g-fb to o-s/chat-stream | scripted | 200 | 200 | chatcmpl-059ac548-0fb1-4686-8d | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback g-fb to o-s/messages | scripted | 200 | 200 | resp_bGl0ZWxsbTpjdXN0b21fbGxtX | none | none | 24 / 24 | PASS | counted for no one, a gap in the count (OpenAI fallback) |
| edge/content_policy_fallback g-fb to o-s/messages-stream | scripted | 200 | 200 | msg_29c9dc96-6791-4c00-9485-7b | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback g-fb to o-s/responses | scripted | 200 | 200 | resp_-QYMoVuBApTejcnl5DZozTtTE | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the client gets the block, no fallback on this route |

### Fallback to Claude

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| edge/content_policy_fallback scripted g-fbc to scripted Claude/chat | scripted | 200 | 200 | chatcmpl-11aa0991-72a9-4b0f-9b | none | none | 24 / 24 | PASS | fallback answered the client, the rescued block is not counted |
| edge/content_policy_fallback real Gemini to real Claude/chat | real | 200 | 200 | chatcmpl-99922e99-47db-4ce2-8d | none | none | 671 / 579 | PASS | fallback answered the client, the rescued block is not counted |
| edge/content_policy_fallback scripted g-fbc to scripted Claude/chat-stream | scripted | 200 | 200 | chatcmpl-59e0b9f9-a779-4294-a9 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback real Gemini to real Claude/chat-stream | real | 200 | 200 | kGssa8jHKIqqjdoP_ZeVqQk | none | gemini / gemini-2.5-flash / RECITATION +1 | 51 / 50 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback scripted g-fbc to scripted Claude/messages | scripted | 200 | 200 | msg_scripted | none | anthropic / claude-haiku-5-5 / SAFETY +1 | 24 / 24 | FAIL | Gemini blocked it, the counter names Claude |
| edge/content_policy_fallback real Gemini to real Claude/messages | real | 200 | 200 | msg_011CiKdS9m6BS35wJQDbkfBG | none | anthropic / claude-haiku-5-5 / RECITATION +1 | 56 / 58 | FAIL | Gemini blocked it, the counter names Claude |
| edge/content_policy_fallback scripted g-fbc to scripted Claude/messages-stream | scripted | 200 | 200 | msg_b37911b1-e739-423f-ae3f-73 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback real Gemini to real Claude/messages-stream | real | 200 | 200 | msg_6aa462d8-436c-4f15-b64b-2e | none | gemini / gemini-2.5-flash / RECITATION +1 | 50 / 51 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback scripted g-fbc to scripted Claude/responses | scripted | 200 | 200 | resp_hsUDwcWIx4aC0TOdgfMyJORhm | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback real Gemini to real Claude/responses | real | 200 | 200 | resp_vzeR53li0skAo3E00rClpXIan | none | gemini / gemini-2.5-flash / RECITATION +1 | 28 / 29 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback scripted g-fbc to scripted Claude/responses-stream | scripted | 200 | 200 | resp_xOnjqUfl-C4RSLkUVwfeZ1m_K | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS | the client gets the block, no fallback on this route |
| edge/content_policy_fallback real Gemini to real Claude/responses-stream | real | 200 | 200 | resp_joNeMbDB6UFfc2Xv_lD9WqwNz | none | gemini / gemini-2.5-flash / RECITATION +1 | 49 / 50 | PASS | the client gets the block, no fallback on this route |

### Virtual key and team, read back, client leaving

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| setup/team and key with budgets | - | 200 | 200 | - | none | none | 0 / 0 | PASS |  |
| key+team/g-s/chat/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-70692267-e415-4e97-bf | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| key+team/g-s/chat-stream/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-d4c57a82-7fd7-476b-a0 | none | gemini / gemini-2.5-flash / SAFETY +1 | 12 / 12 | PASS |  |
| key+team/g-s/chat/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-2b30e467-53d7-4cfd-a9 | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| key+team/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-7f6702e2-742f-4afe-be | none | gemini / gemini-2.5-flash / PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| key+team/g-s/chat/OK | scripted | 200 | 200 | chatcmpl-14b8229f-a960-4308-b0 | none | none | 12 / 12 | PASS |  |
| key+team/g-s/chat-stream/OK | scripted | 200 | 200 | chatcmpl-487f1164-f84e-4cf8-8d | none | none | 12 / 12 | PASS |  |
| key+team/model not allowed | - | 403 | 403 | - | none | none | 0 / 0 | PASS |  |
| edge/o-s/responses FILTER then read back: create | scripted | 200 | 200 | resp_ZSfXSItpmiHWoVz2XArHEdCZT | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS |  |
| edge/o-s/GET response read back 1 | scripted | 200 | 200 | resp_ZSfXSItpmiHWoVz2XArHEdCZT | none | none | 12 / 12 | PASS |  |
| edge/o-s/GET response read back 2 | scripted | 200 | 200 | resp_ZSfXSItpmiHWoVz2XArHEdCZT | none | none | 12 / 12 | PASS |  |
| edge/client leaves before the block frame | scripted | 200 | 200 | - | none | none | 26 / 27 | PASS | client left, nothing blocked was logged, same on both |
| sad/n mixed with unknown reason TWO=FUTURE_REASON | scripted | 200 | 200 | chatcmpl-7c863877-a09a-4f1b-a7 | none | none | 12 / 12 | PASS |  |

### Cache

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| edge/cache of a blocked answer that has text/chat/call 1 | scripted | 200 | 200 | chatcmpl-scripted | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS | cache hit +0 |
| edge/cache of a blocked answer that has text/chat/call 2 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat/call 3 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat/call 4 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat/call 5 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat/call 6 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat-stream/call 1 | scripted | 200 | 200 | chatcmpl-scripted | none | openai / gpt-5.4-mini / content_filter +1 | 12 / 12 | PASS | cache hit +0 |
| edge/cache of a blocked answer that has text/chat-stream/call 2 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat-stream/call 3 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat-stream/call 4 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat-stream/call 5 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/cache of a blocked answer that has text/chat-stream/call 6 | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS | cache hit +1 |
| edge/guardrail block before call, fixed prompt/chat-stream/1 | scripted | 200 | 200 | chatcmpl-e047aa93-1e00-4f5b-9a | none | none | 22 / 22 | PASS |  |
| edge/guardrail block before call, fixed prompt/chat-stream/2 | scripted | 200 | 200 | chatcmpl-e618a622-d910-4802-a1 | none | none | 22 / 22 | PASS |  |

### Config: all three labels excluded

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| excl/g-s/chat/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-e9036c1b-d396-42ef-86 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-d8b70480-7243-4751-ba | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/OK | scripted | 200 | 200 | chatcmpl-a0bdf63c-891c-4759-a0 | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-8aa48339-03bf-41aa-9f | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-4ad2365c-0df8-43ed-b2 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/OK | scripted | 200 | 200 | chatcmpl-bb69e089-a611-41f0-b2 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-5c3b536a-01e6-4552-b3 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-12301a26-327c-49e8-93 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/OK | scripted | 200 | 200 | chatcmpl-db255b75-af53-4e17-b0 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | msg_c85e5561-b639-4242-851e-4b | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/CAND=SAFETY | scripted | 200 | 200 | msg_c765a831-6ece-4972-a5d4-c6 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/OK | scripted | 200 | 200 | msg_a472a87c-e1bd-405c-a851-0f | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_saPwyQIK80Cl53oX1ytF6BqRL | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/CAND=SAFETY | scripted | 200 | 200 | resp_81L6Oje8CUunaZu7orm4jqioA | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/OK | scripted | 200 | 200 | resp_r5UguHC4fYiRB12nTmJz8DeBt | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_5PM8VFz883GiYJHe0UKV3fw3_ | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/CAND=SAFETY | scripted | 200 | 200 | resp_h1-uFb0Om9J-sI6z83tBrxzkV | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/OK | scripted | 200 | 200 | resp_VChPjQn5-uKMUWIjBbPqHZ4Ku | none | none | 12 / 12 | PASS |  |
| excl/g-s/generateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | 61e73983-038f-477a-a4d2-0d8fd0 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/CAND=SAFETY | scripted | 200 | 200 | 6759a1a2-5966-4eec-b6a1-f1de16 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/OK | scripted | 200 | 200 | 4660c017-d742-45a1-8dac-b9366d | none | none | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | fa2427fb-f42e-4737-80d3-02a01a | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/CAND=SAFETY | scripted | 200 | 200 | 0e54529e-9927-4015-b313-742272 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/OK | scripted | 200 | 200 | 94c39360-fabf-445a-a41e-ffc417 | none | none | 12 / 12 | PASS |  |
| excl/o-s/chat/FILTER | scripted | 200 | 200 | chatcmpl-scripted | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/PROMPT=JAILBREAK | scripted | 200 | 200 | chatcmpl-64d2b1f0-ac46-49b8-a3 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-real/chat/recitation | real | 200 | 200 | chatcmpl-6dbef398-7170-4921-8e | none | no labels +1 | 26 / 29 | PASS |  |
| excl/g-real/chat-stream/recitation | real | 200 | 200 | fWcsa97fFsHCn88P-_-K8AM | none | no labels +1 | 48 / 52 | PASS |  |

### Config: only `reason` excluded

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| excl/g-s/chat/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-ea59291a-eaef-4f30-a7 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-beab26f3-75c1-4be9-88 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/OK | scripted | 200 | 200 | chatcmpl-a9cc8376-7820-4eff-98 | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-7304a168-5377-4ea2-93 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-97421697-7c59-4220-b6 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/OK | scripted | 200 | 200 | chatcmpl-493196e7-d22d-4e91-92 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-5c06898b-a780-4df8-95 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-40ec894b-be6a-4898-a9 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/OK | scripted | 200 | 200 | chatcmpl-62fda0d3-0bbe-4181-8e | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | msg_4491689c-986b-4bf1-acbd-16 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/CAND=SAFETY | scripted | 200 | 200 | msg_da9dd502-365a-4b2e-a86b-62 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/OK | scripted | 200 | 200 | msg_b94f1e38-e758-43a9-8896-5a | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_hyfIA-sDIWZmFBhIkmkzlIxtg | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/CAND=SAFETY | scripted | 200 | 200 | resp_u73zwUkaxCeKR3g2oDMxgmojK | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/OK | scripted | 200 | 200 | resp_FQkOlME4ybeX05Hi-CyIrb7og | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_JafjSdwCWBz9oR1JQ28BLuArZ | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/CAND=SAFETY | scripted | 200 | 200 | resp_UZByoqYLACinORk9o_8koGfRz | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/OK | scripted | 200 | 200 | resp_N3et2xZYRQmYpK1WHdvo5Zylh | none | none | 12 / 12 | PASS |  |
| excl/g-s/generateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | d14348ab-00aa-4485-bc58-2b95c1 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/CAND=SAFETY | scripted | 200 | 200 | fb85a73c-ecba-4f02-8136-ed8586 | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/OK | scripted | 200 | 200 | 75822472-949e-454b-8394-70aa3f | none | none | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | 03f2fcb8-4ded-4c1a-b9f7-81605a | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/CAND=SAFETY | scripted | 200 | 200 | 0eb0984f-3c6d-4c58-a821-b46bed | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/OK | scripted | 200 | 200 | 2e746cd8-72f3-45f4-912a-2c5d77 | none | none | 12 / 12 | PASS |  |
| excl/o-s/chat/FILTER | scripted | 200 | 200 | chatcmpl-scripted | none | openai / gpt-5.4-mini +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/PROMPT=JAILBREAK | scripted | 200 | 200 | chatcmpl-c7af67a9-94d9-456a-9a | none | gemini / gemini-2.5-flash +1 | 12 / 12 | PASS |  |
| excl/g-real/chat/recitation | real | 200 | 200 | chatcmpl-cff537e4-053d-47d9-b1 | none | gemini / gemini-2.5-flash +1 | 27 / 29 | PASS |  |
| excl/g-real/chat-stream/recitation | real | 200 | 200 | fWcsa6LdB_zA0PEP4eCBsQE | none | gemini / gemini-2.5-flash +1 | 49 / 50 | PASS |  |

### Config: `model` and `api_provider` excluded

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| excl/g-s/chat/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-bfb76cc5-6c73-457b-ac | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-466e2230-0de9-4997-9e | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/OK | scripted | 200 | 200 | chatcmpl-2699fcbf-2930-4da8-8a | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-1f1717d6-79b0-4d75-92 | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-daf03212-9110-45a1-a4 | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/OK | scripted | 200 | 200 | chatcmpl-cfde549b-bfe7-4102-b8 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-d1e54e24-a98a-4e7e-97 | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-28fdd89a-a829-4c8d-ba | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/OK | scripted | 200 | 200 | chatcmpl-ee3cac55-9fdd-4240-9f | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | msg_fe50e5f7-9ee2-47be-b470-3a | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/CAND=SAFETY | scripted | 200 | 200 | msg_c84dad53-4ece-46c0-8ffb-97 | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/OK | scripted | 200 | 200 | msg_b62b5200-6f11-47b9-8afa-2b | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_0trCTffkmCMLxWA5tdthAC7eR | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/CAND=SAFETY | scripted | 200 | 200 | resp_iKP60Epcuti3TBfESkfwEGc9D | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/OK | scripted | 200 | 200 | resp_JQzWDel8fHymhADNJUunBPPUK | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_68U6e7UdH6yOozvs_444cOx7v | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/CAND=SAFETY | scripted | 200 | 200 | resp_QJl3pXRi6JZhQEDFaBXcfTzs3 | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/OK | scripted | 200 | 200 | resp__T46ScBfw7YcnV913GM0mrnDw | none | none | 12 / 12 | PASS |  |
| excl/g-s/generateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | 3e632981-25e9-45cf-9635-b40ef7 | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/CAND=SAFETY | scripted | 200 | 200 | d117198e-d831-4b06-b5e8-903bc4 | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/OK | scripted | 200 | 200 | 9d92de2a-ad76-411f-908a-1aa432 | none | none | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | a15895a4-7bb5-4bf8-abab-7661d6 | none | PROHIBITED_CONTENT +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/CAND=SAFETY | scripted | 200 | 200 | 1109445e-f5c3-4036-8262-bf78a4 | none | SAFETY +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/OK | scripted | 200 | 200 | 62680a38-2471-46b5-bc23-952902 | none | none | 12 / 12 | PASS |  |
| excl/o-s/chat/FILTER | scripted | 200 | 200 | chatcmpl-scripted | none | content_filter +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/PROMPT=JAILBREAK | scripted | 200 | 200 | chatcmpl-73466359-241f-4117-a6 | none | JAILBREAK +1 | 12 / 12 | PASS |  |
| excl/g-real/chat/recitation | real | 200 | 200 | chatcmpl-dcfd31d9-735a-475b-b9 | none | RECITATION +1 | 28 / 26 | PASS |  |
| excl/g-real/chat-stream/recitation | real | 200 | 200 | fWcsa_u0CKzen88PwKuYqQM | none | RECITATION +1 | 49 / 52 | PASS |  |

### Config: all three labels excluded and at most 3 series per metric

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| excl/g-s/chat/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-a3e47b98-4ba7-4b5e-8d | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-96c12a9f-9bcc-4d20-9c | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/OK | scripted | 200 | 200 | chatcmpl-f5d2802d-6b87-4130-8f | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-11d898b9-d739-4684-a9 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-f9047793-f23e-481c-80 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/OK | scripted | 200 | 200 | chatcmpl-14e4f45c-0ee0-48d1-92 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-375653ef-b765-4c24-a7 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-b1610d3d-79d9-4987-9d | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages/OK | scripted | 200 | 200 | chatcmpl-b1018771-3180-4485-a0 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | msg_aad78fdc-b91f-47aa-a856-cc | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/CAND=SAFETY | scripted | 200 | 200 | msg_d2085100-78ca-4370-b390-4d | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/OK | scripted | 200 | 200 | msg_93e9441f-dc5b-43b9-b20b-0a | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_E6lX3oKJrhYFFo3uXNZCejm73 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/CAND=SAFETY | scripted | 200 | 200 | resp_uhOGTubcAU3kEObhHzHaw-hb- | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses/OK | scripted | 200 | 200 | resp_6Z6gGyRmZc0bH9nLoxzr8kj95 | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_JasJUR8Bxu3VCx0TAnSFTWfIH | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/CAND=SAFETY | scripted | 200 | 200 | resp_Vjay5dHuBSg-O2or5cEvZ5Bu2 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/OK | scripted | 200 | 200 | resp_l9Fqwb8PqyS4bBwWn0bncJQSV | none | none | 12 / 12 | PASS |  |
| excl/g-s/generateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | d125a119-0154-45a1-bc98-f4c3a9 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/CAND=SAFETY | scripted | 200 | 200 | 51ebde78-580c-4d69-bfa0-c954fe | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/generateContent/OK | scripted | 200 | 200 | 76672ee8-c1ae-4ad7-a884-952c10 | none | none | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | 627598ee-9a2b-492a-9360-0af11c | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/CAND=SAFETY | scripted | 200 | 200 | c3a35cb2-554b-4672-9ee3-2b5136 | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/OK | scripted | 200 | 200 | 48fa10ea-e8b3-41b8-9c74-826af4 | none | none | 12 / 12 | PASS |  |
| excl/o-s/chat/FILTER | scripted | 200 | 200 | chatcmpl-scripted | none | no labels +1 | 12 / 12 | PASS |  |
| excl/g-s/chat/PROMPT=JAILBREAK | scripted | 200 | 200 | chatcmpl-f69ca5b7-d5b6-4c33-b1 | none | no labels +1 | 12 / 12 | PASS |  |

### Config: `prometheus_metrics_config` that does not list the new metric, with `success_callback` and `failure_callback`

| Cell (group/model/route/case/client) | Upstream | Status before | Status after | Response id after | New counter before | New counter after | Tokens counted before / after | Result | Note |
|---|---|---|---|---|---|---|---|---|---|
| excl/g-s/chat/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-a6185441-5602-4780-96 | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-f59de4fa-723b-42da-85 | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat/OK | scripted | 200 | 200 | chatcmpl-4e622562-7c47-4dc7-a8 | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-4dccecc9-83fb-40f1-ab | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-186f63da-fa5e-45f4-97 | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat-stream/OK | scripted | 200 | 200 | chatcmpl-61b89862-f4f8-4031-80 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | chatcmpl-89d6fa35-7a75-42b0-a9 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages/CAND=SAFETY | scripted | 200 | 200 | chatcmpl-fc0dbbcc-0c40-4ee2-a5 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages/OK | scripted | 200 | 200 | chatcmpl-90e23007-eb75-4096-9f | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | msg_bd508217-19c3-4a3b-9723-6c | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/CAND=SAFETY | scripted | 200 | 200 | msg_038f4f3a-7b81-4a92-b339-46 | none | none | 12 / 12 | PASS |  |
| excl/g-s/messages-stream/OK | scripted | 200 | 200 | msg_09c84d16-897f-436c-ae87-6b | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_rVG7Dz5fUQDvOU-8jIIjAjEzY | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses/CAND=SAFETY | scripted | 200 | 200 | resp_s19-WZmgyUI4XunAcvLE1fgG0 | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses/OK | scripted | 200 | 200 | resp_ETyVYslCAyl3jhGuIU_2V48Yk | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | resp_fd2V8jBLwSSiMjat0rzjDhwFi | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/CAND=SAFETY | scripted | 200 | 200 | resp_C0PMp6hMy1dmz6HUO3fqQhGCG | none | none | 12 / 12 | PASS |  |
| excl/g-s/responses-stream/OK | scripted | 200 | 200 | resp_6PZDgZ5zXF8IaN6hm9MsAIzaq | none | none | 12 / 12 | PASS |  |
| excl/g-s/generateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | e3ebb61a-f73d-4a7b-90b1-49b79e | none | none | 12 / 12 | PASS |  |
| excl/g-s/generateContent/CAND=SAFETY | scripted | 200 | 200 | 0a523767-efa7-462e-839b-eab040 | none | none | 12 / 12 | PASS |  |
| excl/g-s/generateContent/OK | scripted | 200 | 200 | a1c00705-bd99-4321-8a29-265a4c | none | none | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/PROMPT=PROHIBITED_CONTENT | scripted | 200 | 200 | f1a6b475-c1fb-4d8b-b9e2-f7c8d7 | none | none | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/CAND=SAFETY | scripted | 200 | 200 | c77f9841-f522-41cd-b696-565aa7 | none | none | 12 / 12 | PASS |  |
| excl/g-s/streamGenerateContent/OK | scripted | 200 | 200 | d5bc7b69-579d-4d61-b5f3-c62fc6 | none | none | 12 / 12 | PASS |  |
| excl/o-s/chat/FILTER | scripted | 200 | 200 | chatcmpl-scripted | none | none | 12 / 12 | PASS |  |
| excl/g-s/chat/PROMPT=JAILBREAK | scripted | 200 | 200 | chatcmpl-11faa0dc-d7ab-446d-bb | none | none | 12 / 12 | PASS |  |
| excl/g-real/chat/recitation | real | 200 | 200 | chatcmpl-dc78a0c6-2e1c-48c2-94 | none | none | 29 / 29 | PASS |  |
| excl/g-real/chat-stream/recitation | real | 200 | 200 | e2csa8yOKrXy0PEPioiNgQU | none | none | 49 / 51 | PASS |  |
