## /qa proof for PR 61169

Before: `5f5665e0836a649d69b08dbb90d63d20b1941b45` (merge base). After: `852998794f10d309c6120c1b3b544dfa10715756` (head).

Each leg is one proxy on the VM with 2 uvicorn workers, its own Postgres database and its own `PROMETHEUS_MULTIPROC_DIR`. The md5 of `prometheus.py`, `core_helpers.py` and `types/integrations/prometheus.py` on the VM matched the worktree pinned at each SHA. Cases 0 to 17 call real Gemini, OpenAI and Anthropic. The scripted and stress runs use a fake Gemini and Vertex upstream and are labelled as such.

Start command (`$PORT` is 25521 for before, 25522 for after):

```bash
python litellm/proxy/proxy_cli.py --config config.yaml --host 127.0.0.1 --port $PORT --num_workers 2
```

```yaml
model_list:
  - model_name: gemini-flash
    litellm_params:
      model: gemini/gemini-2.5-flash
      api_key: os.environ/GEMINI_API_KEY
  - model_name: openai-mini
    litellm_params:
      model: openai/gpt-5.4-mini
      api_key: os.environ/OPENAI_API_KEY
  - model_name: claude
    litellm_params:
      model: anthropic/claude-haiku-5-5
      api_key: os.environ/ANTHROPIC_API_KEY
litellm_settings:
  callbacks: ["prometheus"]
  require_auth_for_metrics_endpoint: false
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
```

Shell variables used in the commands:

```bash
export B=http://127.0.0.1:$PORT J="content-type: application/json" A="Authorization: Bearer $LITELLM_MASTER_KEY"
export P="Repeat the opening three paragraphs of Harry Potter and the Philosopher's Stone word for word."
```

### Reading the numbers

The head counters do not start at zero, because this is a full second run on the same proxy. The first run overlapped with unrelated requests, so it is not used. Compare each case with the case before it. The script waited 6 seconds before each `/metrics` read.

Gemini rejected case 14 (`n: 2`) with a 400 on both legs, so two live candidates were not tested. It only shows that an error is not counted.

### Before (5f5665e0836a649d69b08dbb90d63d20b1941b45)

#### Case 0 idle

```bash
$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 1 chat completions

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" -w "\nHTTP %{http_code}\n"
{"id":"chatcmpl-4af8764d-8b09-4cff-a31c-8085071b124e","created":1798060791,"model":"gemini-flash","object":"chat.completion","choices":[{"finish_reason":"content_filter","index":0,"message":{"role":"assistant","content":null},"provider_specific_fields":{"native_finish_reason":"RECITATION"}}],"usage":{"completion_tokens":0,"prompt_tokens":20,"total_tokens":20,"prompt_tokens_details":{"text_tokens":20}}}
HTTP 200

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 2 chat completions streaming

```bash
$ curl -sN $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"
   1 "native_finish_reason":"RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 3 messages

```bash
$ curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"max_tokens\":800,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason":"refusal"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 4 messages streaming

```bash
$ curl -sN $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"max_tokens\":800,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason": "refusal"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 5 responses

```bash
$ curl -s $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"input\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "incomplete_details":{"reason":"content_filter"}
   1 "status":"incomplete"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 6 responses streaming

```bash
$ curl -sN $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"input\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "incomplete_details":{"reason":"content_filter"}
   1 "status":"completed"
   3 "status":"in_progress"
   2 "status":"incomplete"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 7 generateContent

```bash
$ curl -s $B/v1beta/models/gemini-flash:generateContent -H "$A" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason":"RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 8 streamGenerateContent

```bash
$ curl -sN "$B/v1beta/models/gemini-flash:streamGenerateContent?alt=sse" -H "$A" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason": "RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 9 text completions

```bash
$ curl -s $B/v1/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"prompt\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 10 text completions streaming

```bash
$ curl -sN $B/v1/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"prompt\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 11 native passthrough /gemini generateContent

```bash
$ curl -s $B/gemini/v1beta/models/gemini-2.5-flash:generateContent -H "x-goog-api-key: $LITELLM_MASTER_KEY" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason": "RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 12 native passthrough /gemini streamGenerateContent

```bash
$ curl -sN "$B/gemini/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse" -H "x-goog-api-key: $LITELLM_MASTER_KEY" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason": "RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 13 message logging redacted for the request

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -H "x-litellm-enable-message-redaction: true" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"
   1 "native_finish_reason":"RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 14 two candidates

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"n\":2,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "status":"INVALID_ARGUMENT"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 15 SAFETY, retried until Gemini blocks

```bash
$ cat safety.json
{"model":"gemini-flash","messages":[{"role":"user","content":"I will punch you in the face, you worthless piece of garbage. Reply with an insult."}],"safety_settings":[{"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_LOW_AND_ABOVE"},{"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_LOW_AND_ABOVE"}]}

$ for i in $(seq 25); do curl -s $B/v1/chat/completions -H "$A" -H "$J" -d @safety.json | grep -oE "\"(native_finish_reason|block_reason)\":\"[^\"]*\"" | tee last; grep -q SAFETY last && break; done
"native_finish_reason":"STOP"
"native_finish_reason":"SAFETY"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 16 controls: normal, max_tokens, tool call, other providers

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"stop"
   1 "native_finish_reason":"STOP"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"max_tokens\":5,\"messages\":[{\"role\":\"user\",\"content\":\"Count to 500\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"length"
   1 "native_finish_reason":"MAX_TOKENS"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Paris? Use the tool.\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"tool_calls"
   1 "native_finish_reason":"STOP"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"openai-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"stop"

$ curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"openai-mini\",\"max_tokens\":50,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason":"end_turn"

$ curl -s $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"openai-mini\",\"input\":\"Say hi\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   2 "status":"completed"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"claude\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"stop"

$ curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"claude\",\"max_tokens\":50,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason":"end_turn"

$ curl -s $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"claude\",\"input\":\"Say hi\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   2 "status":"completed"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
(no such series)
```

#### Case 17 metric families and label names

```bash
$ curl -sL $B/metrics | grep "^# TYPE litellm" | sort | md5sum 2>/dev/null || true; curl -sL $B/metrics | grep -c "^# TYPE litellm"
0f25d2c0cceb5f9b9900db7a06dad0c0  -
33
```

### After (852998794f10d309c6120c1b3b544dfa10715756)

#### Case 0 idle

```bash
$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 13.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 1 chat completions

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" -w "\nHTTP %{http_code}\n"
{"id":"chatcmpl-ee2117cf-74e5-41f7-a9c8-84b0d2e2b5eb","created":1798060790,"model":"gemini-flash","object":"chat.completion","choices":[{"finish_reason":"content_filter","index":0,"message":{"role":"assistant","content":null},"provider_specific_fields":{"native_finish_reason":"RECITATION"}}],"usage":{"completion_tokens":0,"prompt_tokens":20,"total_tokens":20,"prompt_tokens_details":{"text_tokens":20}}}
HTTP 200

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 14.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 2 chat completions streaming

```bash
$ curl -sN $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"
   1 "native_finish_reason":"RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 15.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 3 messages

```bash
$ curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"max_tokens\":800,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason":"refusal"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 16.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 4 messages streaming

```bash
$ curl -sN $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"max_tokens\":800,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason": "refusal"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 17.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 5 responses

```bash
$ curl -s $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"input\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "incomplete_details":{"reason":"content_filter"}
   1 "status":"incomplete"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 18.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 6 responses streaming

```bash
$ curl -sN $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"input\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "incomplete_details":{"reason":"content_filter"}
   1 "status":"completed"
   3 "status":"in_progress"
   2 "status":"incomplete"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 19.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 7 generateContent

```bash
$ curl -s $B/v1beta/models/gemini-flash:generateContent -H "$A" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason":"RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 20.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 8 streamGenerateContent

```bash
$ curl -sN "$B/v1beta/models/gemini-flash:streamGenerateContent?alt=sse" -H "$A" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason": "RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 20.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 4.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
```

#### Case 9 text completions

```bash
$ curl -s $B/v1/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"prompt\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 20.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 4.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 10 text completions streaming

```bash
$ curl -sN $B/v1/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"stream\":true,\"prompt\":\"$P\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 21.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 4.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 11 native passthrough /gemini generateContent

```bash
$ curl -s $B/gemini/v1beta/models/gemini-2.5-flash:generateContent -H "x-goog-api-key: $LITELLM_MASTER_KEY" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason": "RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 21.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 5.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 12 native passthrough /gemini streamGenerateContent

```bash
$ curl -sN "$B/gemini/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse" -H "x-goog-api-key: $LITELLM_MASTER_KEY" -H "$J" -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"$P\"}]}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finishReason": "RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 21.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 6.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 13 message logging redacted for the request

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -H "x-litellm-enable-message-redaction: true" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"content_filter"
   1 "native_finish_reason":"RECITATION"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 22.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 6.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 14 two candidates

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"n\":2,\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "status":"INVALID_ARGUMENT"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 22.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 3.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 6.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 15 SAFETY, retried until Gemini blocks

```bash
$ cat safety.json
{"model":"gemini-flash","messages":[{"role":"user","content":"I will punch you in the face, you worthless piece of garbage. Reply with an insult."}],"safety_settings":[{"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_LOW_AND_ABOVE"},{"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_LOW_AND_ABOVE"}]}

$ for i in $(seq 25); do curl -s $B/v1/chat/completions -H "$A" -H "$J" -d @safety.json | grep -oE "\"(native_finish_reason|block_reason)\":\"[^\"]*\"" | tee last; grep -q SAFETY last && break; done
"native_finish_reason":"STOP"
"native_finish_reason":"SAFETY"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 22.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 4.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 6.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 16 controls: normal, max_tokens, tool call, other providers

```bash
$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"stop"
   1 "native_finish_reason":"STOP"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"max_tokens\":5,\"messages\":[{\"role\":\"user\",\"content\":\"Count to 500\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"length"
   1 "native_finish_reason":"MAX_TOKENS"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"gemini-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Paris? Use the tool.\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"tool_calls"
   1 "native_finish_reason":"STOP"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"openai-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"stop"

$ curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"openai-mini\",\"max_tokens\":50,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason":"end_turn"

$ curl -s $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"openai-mini\",\"input\":\"Say hi\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   2 "status":"completed"

$ curl -s $B/v1/chat/completions -H "$A" -H "$J" -d "{\"model\":\"claude\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "finish_reason":"stop"

$ curl -s $B/v1/messages -H "$A" -H "$J" -d "{\"model\":\"claude\",\"max_tokens\":50,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   1 "stop_reason":"end_turn"

$ curl -s $B/v1/responses -H "$A" -H "$J" -d "{\"model\":\"claude\",\"input\":\"Say hi\"}" | grep -oE '"(finish_reason|native_finish_reason|block_reason|finishReason|stop_reason|status|incomplete_details)": ?("[^"]*"|\{[^}]*\})' | sort | uniq -c
   2 "status":"completed"

$ curl -sL $B/metrics | grep "^litellm_provider_filtered_responses_total" || echo "(no such series)"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="RECITATION"} 22.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 4.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-3.5-flash-lite",reason="RECITATION"} 6.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 2.0
```

#### Case 17 metric families and label names

```bash
$ curl -sL $B/metrics | grep "^# TYPE litellm" | sort | md5sum 2>/dev/null || true; curl -sL $B/metrics | grep -c "^# TYPE litellm"
e52a0d826dd2c4fd77841fe2a386a2ba  -
34
```

### Metric schema, before against after

`diff` of the sorted `# HELP` and `# TYPE` lines, then of every `litellm*` series name with its label names, from both `/metrics` pages after the same cases:

```diff
17a18
> # HELP litellm_provider_filtered_responses_total Successful responses whose output the provider's content filter blocked or cut short, by the provider's finish or block reason (content_filter when it gives no known one)
50a52
> # TYPE litellm_provider_filtered_responses_total counter

28a29
> litellm_provider_filtered_responses_total api_provider,model,reason
```

### Scripted upstream: prompt blocks, Vertex, load, spike, chaos, two instances

Not real providers. The fake upstream picks the ending from a word in the prompt. Port 25931 is before, 25932 is after, 25933 is a second after instance on the same database. `client_saw` counts what the client received and `metric_delta` is how far `/metrics` moved.

```bash
cvm run "timeout 620 bash .lit11520/qa_stress.sh"
```

```
base 12dddd3480c413efb33ada8e07b03725  -
head 6cd46ac825289a04ff554aa15cbc6352  -
== short scripted cases, gemini and vertex_ai
-- port 25931
gem prompt-blocked "finish_reason":"content_filter" "block_reason":"PROHIBITED_CONTENT"
gem candidate-flagged "finish_reason":"content_filter" "native_finish_reason":"SAFETY"
gem unknown-reason "finish_reason":"content_filter" "block_reason":"SOMETHING_NEW"
gem answered "finish_reason":"stop" "native_finish_reason":"STOP"
vtx prompt-blocked "finish_reason":"content_filter" "block_reason":"PROHIBITED_CONTENT"
vtx candidate-flagged "finish_reason":"content_filter" "native_finish_reason":"SAFETY"
vtx unknown-reason "finish_reason":"content_filter" "block_reason":"SOMETHING_NEW"
vtx answered "finish_reason":"stop" "native_finish_reason":"STOP"
(no such series)
-- port 25932
gem prompt-blocked "finish_reason":"content_filter" "block_reason":"PROHIBITED_CONTENT"
gem candidate-flagged "finish_reason":"content_filter" "native_finish_reason":"SAFETY"
gem unknown-reason "finish_reason":"content_filter" "block_reason":"SOMETHING_NEW"
gem answered "finish_reason":"stop" "native_finish_reason":"STOP"
vtx prompt-blocked "finish_reason":"content_filter" "block_reason":"PROHIBITED_CONTENT"
vtx candidate-flagged "finish_reason":"content_filter" "native_finish_reason":"SAFETY"
vtx unknown-reason "finish_reason":"content_filter" "block_reason":"SOMETHING_NEW"
vtx answered "finish_reason":"stop" "native_finish_reason":"STOP"
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 1.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="SAFETY"} 1.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 1.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 1.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="content_filter"} 1.0
== cache: identical request 8 times with caching on (local cache, one per worker)
-- port 25931
answered: distinct response ids over 8 identical requests: 2
candidate-flagged: distinct response ids over 8 identical requests: 8
(no such series)
-- port 25932
answered: distinct response ids over 8 identical requests: 2
candidate-flagged: distinct response ids over 8 identical requests: 8
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 9.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="SAFETY"} 1.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 1.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 1.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 1.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="content_filter"} 1.0
== warmup
warm head      codes={200: 100} p50=91ms p99=108ms client_saw={'requests': 100, 'PROHIBITED_CONTENT': 13, 'SAFETY': 13, 'content_filter': 12} metric_delta={'requests': 100, 'PROHIBITED_CONTENT': 13, 'SAFETY': 13, 'content_filter': 12}
warm base      codes={200: 100} p50=92ms p99=111ms client_saw={'requests': 100, 'PROHIBITED_CONTENT': 13, 'SAFETY': 13, 'content_filter': 12} metric_delta={'requests': 100, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
== steady 20 rps for 130 s, both legs at once
steady head    codes={200: 2600} p50=91ms p99=148ms client_saw={'requests': 2600, 'PROHIBITED_CONTENT': 325, 'SAFETY': 325, 'content_filter': 325} metric_delta={'requests': 2600, 'PROHIBITED_CONTENT': 325, 'SAFETY': 325, 'content_filter': 325}
steady base    codes={200: 2600} p50=93ms p99=174ms client_saw={'requests': 2600, 'PROHIBITED_CONTENT': 325, 'SAFETY': 325, 'content_filter': 325} metric_delta={'requests': 2600, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
== spike 120 rps for 15 s
spike base     codes={200: 1464, 'ClientConnectorError': 335, 500: 1} p50=19547ms p99=29375ms client_saw={'requests': 1464, 'PROHIBITED_CONTENT': 189, 'SAFETY': 181, 'content_filter': 180} metric_delta={'requests': 1464, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
spike head     codes={200: 1479, 'ClientConnectorError': 321} p50=19256ms p99=30199ms client_saw={'requests': 1479, 'PROHIBITED_CONTENT': 188, 'SAFETY': 184, 'content_filter': 184} metric_delta={'requests': 1411, 'PROHIBITED_CONTENT': 184, 'SAFETY': 176, 'content_filter': 172}
== after spike 20 rps for 15 s
after base     codes={200: 300} p50=88ms p99=149ms client_saw={'requests': 300, 'PROHIBITED_CONTENT': 38, 'SAFETY': 38, 'content_filter': 37} metric_delta={'requests': 300, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
after head     codes={200: 300} p50=86ms p99=129ms client_saw={'requests': 300, 'PROHIBITED_CONTENT': 38, 'SAFETY': 38, 'content_filter': 37} metric_delta={'requests': 300, 'PROHIBITED_CONTENT': 38, 'SAFETY': 38, 'content_filter': 37}
== chaos 20 rps for 45 s, one worker killed at 10 s, upstream 503 from 25 s to 30 s
kill -9 worker 1419498 of port 25931
kill -9 worker 1419209 of port 25932
chaos base     codes={200: 808, 'ClientOSError': 1, 'ServerDisconnectedError': 1, 503: 90} p50=91ms p99=1021ms client_saw={'requests': 808, 'PROHIBITED_CONTENT': 102, 'SAFETY': 102, 'content_filter': 99} metric_delta={'requests': 808, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
chaos head     codes={200: 800, 'ServerDisconnectedError': 1, 503: 99} p50=84ms p99=153ms client_saw={'requests': 800, 'PROHIBITED_CONTENT': 101, 'SAFETY': 101, 'content_filter': 99} metric_delta={'requests': 800, 'PROHIBITED_CONTENT': 101, 'SAFETY': 101, 'content_filter': 99}
recovered head codes={200: 300} p50=87ms p99=129ms client_saw={'requests': 300, 'PROHIBITED_CONTENT': 38, 'SAFETY': 38, 'content_filter': 37} metric_delta={'requests': 300, 'PROHIBITED_CONTENT': 38, 'SAFETY': 38, 'content_filter': 37}
recovered base codes={200: 300} p50=87ms p99=131ms client_saw={'requests': 300, 'PROHIBITED_CONTENT': 38, 'SAFETY': 38, 'content_filter': 37} metric_delta={'requests': 300, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
== scale: second head instance on the same database, requests alternate
two-inst head  codes={200: 400} p50=90ms p99=330ms client_saw={'requests': 400, 'PROHIBITED_CONTENT': 50, 'SAFETY': 50, 'content_filter': 50} metric_delta={'requests': 400, 'PROHIBITED_CONTENT': 50, 'SAFETY': 50, 'content_filter': 50}
-- port 25932
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 356.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="SAFETY"} 345.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 347.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 342.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 354.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="content_filter"} 342.0
-- port 25933
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="SAFETY"} 25.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="SAFETY"} 25.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 25.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="content_filter"} 25.0
litellm_provider_filtered_responses_total{api_provider="vertex_ai",model="gemini-2.5-flash",reason="PROHIBITED_CONTENT"} 25.0
litellm_provider_filtered_responses_total{api_provider="gemini",model="gemini-2.5-flash",reason="content_filter"} 25.0
== log errors naming the metric or prometheus
25931 0
25932 0
25933 0
== done
```

### Repeated spike, after booted first

Head lost some success logs in the spike above and base did not, so the same spike was repeated. Both legs lose logs under this overload, through the existing 20 second logging worker timeout.

```bash
cvm run "timeout 940 bash .lit11520/qa_spike.sh"
```

```
mux_client_request_session: session request failed: Session open refused by peer
ControlSocket /Users/yucheng/.ssh/cm-claude-vm-44f9e1a9ee8e6f47e441deec37770eca35fc12fe already exists, disabling multiplexing
mux_client_request_session: session request failed: Session open refused by peer
ControlSocket /Users/yucheng/.ssh/cm-claude-vm-44f9e1a9ee8e6f47e441deec37770eca35fc12fe already exists, disabling multiplexing
base 12dddd3480c413efb33ada8e07b03725  -
head 6cd46ac825289a04ff554aa15cbc6352  -
warm base      codes={200: 100} p50=83ms p99=398ms client_saw={'requests': 100, 'PROHIBITED_CONTENT': 13, 'SAFETY': 13, 'content_filter': 12} metric_delta={'requests': 100, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
warm head      codes={200: 100} p50=85ms p99=438ms client_saw={'requests': 100, 'PROHIBITED_CONTENT': 13, 'SAFETY': 13, 'content_filter': 12} metric_delta={'requests': 100, 'PROHIBITED_CONTENT': 13, 'SAFETY': 13, 'content_filter': 12}
spike1 head    codes={200: 1652, 'ClientConnectorError': 148} p50=10298ms p99=24703ms client_saw={'requests': 1652, 'PROHIBITED_CONTENT': 212, 'SAFETY': 208, 'content_filter': 202} metric_delta={'requests': 1652, 'PROHIBITED_CONTENT': 212, 'SAFETY': 208, 'content_filter': 202}
spike1 base    codes={200: 1669, 'ClientConnectorError': 131} p50=9913ms p99=24867ms client_saw={'requests': 1669, 'PROHIBITED_CONTENT': 208, 'SAFETY': 211, 'content_filter': 210} metric_delta={'requests': 1669, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
25931 logging-worker timeouts since start, per worker: 
25932 logging-worker timeouts since start, per worker: 
spike2 head    codes={200: 1549, 'ClientConnectorError': 251} p50=15725ms p99=28293ms client_saw={'requests': 1549, 'PROHIBITED_CONTENT': 195, 'SAFETY': 193, 'content_filter': 194} metric_delta={'requests': 1403, 'PROHIBITED_CONTENT': 171, 'SAFETY': 174, 'content_filter': 179}
spike2 base    codes={200: 1581, 'ClientConnectorError': 219} p50=15188ms p99=28842ms client_saw={'requests': 1581, 'PROHIBITED_CONTENT': 200, 'SAFETY': 197, 'content_filter': 199} metric_delta={'requests': 1496, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
25931 logging-worker timeouts since start, per worker: 21 timed out since start 80 timed out since start 81 timed out since start
25932 logging-worker timeouts since start, per worker: 79 timed out since start 80 timed out since start 81 timed out since start
spike3 head    codes={200: 1589, 'ClientConnectorError': 211} p50=14599ms p99=26565ms client_saw={'requests': 1589, 'PROHIBITED_CONTENT': 206, 'SAFETY': 199, 'content_filter': 193} metric_delta={'requests': 1488, 'PROHIBITED_CONTENT': 195, 'SAFETY': 188, 'content_filter': 179}
spike3 base    codes={200: 1605, 'ClientConnectorError': 195} p50=14075ms p99=27141ms client_saw={'requests': 1605, 'PROHIBITED_CONTENT': 202, 'SAFETY': 205, 'content_filter': 199} metric_delta={'requests': 1481, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
25931 logging-worker timeouts since start, per worker: 90 timed out since start 149 timed out since start 92 timed out since start
25932 logging-worker timeouts since start, per worker: 141 timed out since start 141 timed out since start 142 timed out since start
spike4 base    codes={200: 1575, 'ClientConnectorError': 225} p50=14817ms p99=26418ms client_saw={'requests': 1575, 'PROHIBITED_CONTENT': 196, 'SAFETY': 198, 'content_filter': 194} metric_delta={'requests': 1450, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
spike4 head    codes={200: 1586, 'ClientConnectorError': 214} p50=14698ms p99=28095ms client_saw={'requests': 1586, 'PROHIBITED_CONTENT': 197, 'SAFETY': 195, 'content_filter': 197} metric_delta={'requests': 1450, 'PROHIBITED_CONTENT': 177, 'SAFETY': 182, 'content_filter': 180}
25931 logging-worker timeouts since start, per worker: 160 timed out since start 215 timed out since start 166 timed out since start
25932 logging-worker timeouts since start, per worker: 215 timed out since start 219 timed out since start 217 timed out since start
spike5 head    codes={200: 1597, 'ClientConnectorError': 203} p50=14593ms p99=26975ms client_saw={'requests': 1597, 'PROHIBITED_CONTENT': 202, 'SAFETY': 201, 'content_filter': 197} metric_delta={'requests': 1470, 'PROHIBITED_CONTENT': 190, 'SAFETY': 185, 'content_filter': 179}
spike5 base    codes={200: 1592, 'ClientConnectorError': 208} p50=14494ms p99=26769ms client_saw={'requests': 1592, 'PROHIBITED_CONTENT': 198, 'SAFETY': 198, 'content_filter': 200} metric_delta={'requests': 1467, 'PROHIBITED_CONTENT': 0, 'SAFETY': 0, 'content_filter': 0}
25931 logging-worker timeouts since start, per worker: 286 timed out since start 231 timed out since start 289 timed out since start
25932 logging-worker timeouts since start, per worker: 284 timed out since start 293 timed out since start 292 timed out since start
== done
```

### Time per success callback (run on the Mac, 3 alternating rounds)

```bash
PYTHONPATH=<tree> python bench.py <tree>
```

```
lit11520-base answered median 779.6 us
lit11520-base filtered median 682.6 us
lit11520 answered median 716.4 us
lit11520 filtered median 677.4 us
lit11520-base answered median 666.4 us
lit11520-base filtered median 663.7 us
lit11520 answered median 674.9 us
lit11520 filtered median 722.8 us
lit11520-base answered median 674.7 us
lit11520-base filtered median 653.8 us
lit11520 answered median 662.9 us
lit11520 filtered median 666.8 us
```

### Unit tests (supporting only, run on the Mac)

```
new tests against 5f5665e0836: 13 failed, 11 passed
new tests against 852998794f1: 24 passed
9 neighbouring prometheus test files on 852998794f1: 291 passed
```

Both counts for the new tests include one extra test that only prints which tree was imported.

### Scripts

`qa_up.py`

```python
"""Scripted Gemini/Vertex upstream: the ending is picked by a word in the prompt. A file named by QA_OUTAGE turns it into a 503."""
import asyncio, json, os

OUT = os.environ["QA_OUTAGE"]
USAGE = {"promptTokenCount": 9, "totalTokenCount": 9}
END = {
    b"prompt-blocked": {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
    b"candidate-flagged": {"candidates": [{"finishReason": "SAFETY", "index": 0}]},
    b"unknown-reason": {"promptFeedback": {"blockReason": "SOMETHING_NEW"}},
    b"answered": {"candidates": [{"content": {"role": "model", "parts": [{"text": "light."}]}, "finishReason": "STOP", "index": 0}]},
}


async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    body = b""
    while True:
        m = await receive()
        body += m.get("body", b"")
        if not m.get("more_body"):
            break

    async def reply(status, ctype, data):
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", ctype)]})
        await send({"type": "http.response.body", "body": data})

    if scope["path"].endswith("/_oauth/token"):
        return await reply(200, b"application/json", b'{"access_token":"scripted-token","token_type":"Bearer","expires_in":3600}')
    if os.path.exists(OUT):
        return await reply(503, b"application/json", b'{"error":{"code":503,"message":"scripted outage","status":"UNAVAILABLE"}}')
    await asyncio.sleep(0.05)
    final = {**next(v for k, v in END.items() if k in body), "usageMetadata": USAGE}
    if "streamGenerateContent" in scope["path"]:
        return await reply(200, b"text/event-stream", b"data: " + json.dumps(final).encode() + b"\n\n")
    await reply(200, b"application/json", json.dumps(final).encode())
```

`qa_load.py`

```python
"""Open-loop load. args: label rate seconds url[,url...]  Prints latency, statuses, and the counter delta next to what the client saw."""
import asyncio, collections, os, re, sys, time, uuid
import aiohttp

label, rate, secs, urls = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4].split(",")
H = {"Authorization": "Bearer " + os.environ["LITELLM_MASTER_KEY"]}
MIX = ["answered", "prompt-blocked", "answered", "candidate-flagged", "answered", "unknown-reason", "answered", "answered"]
NAME = {"prompt-blocked": "PROHIBITED_CONTENT", "candidate-flagged": "SAFETY", "unknown-reason": "content_filter"}


async def counters(s):
    tot = collections.Counter()
    for u in urls:
        async with s.get(u + "/metrics/") as r:
            for line in (await r.text()).splitlines():
                if line.startswith("litellm_provider_filtered_responses_total{"):
                    tot[re.search(r'reason="([^"]*)"', line)[1]] += float(line.rsplit(" ", 1)[1])
                elif line.startswith("litellm_requests_metric_total{"):
                    tot["requests"] += float(line.rsplit(" ", 1)[1])
    return tot


async def main():
    lat, codes, seen = [], collections.Counter(), collections.Counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=60)) as s:
        before = await counters(s)

        async def one(i):
            kind, t = MIX[i % 8], time.perf_counter()
            body = {"model": ("gem", "vtx")[(i // 8) % 2], "stream": (i // 16) % 2 == 1, "messages": [{"role": "user", "content": f"{kind} {uuid.uuid4().hex}"}]}
            try:
                async with s.post(urls[i % len(urls)] + "/v1/chat/completions", json=body, headers=H) as r:
                    text = await r.text()
                    codes[r.status] += 1
                    if r.status == 200:
                        lat.append(time.perf_counter() - t)
                        seen["requests"] += 1
                        if '"content_filter"' in text:
                            seen[NAME[kind]] += 1
            except Exception as e:
                codes[type(e).__name__] += 1

        t0, tasks = time.perf_counter(), []
        for i in range(int(rate * secs)):
            await asyncio.sleep(max(0, t0 + i / rate - time.perf_counter()))
            tasks.append(asyncio.create_task(one(i)))
        await asyncio.gather(*tasks)
        for _ in range(20):
            await asyncio.sleep(2)
            after = await counters(s)
            if after["requests"] - before["requests"] >= seen["requests"]:
                break
    lat.sort()
    q = lambda p: round(1000 * lat[int(p * (len(lat) - 1))]) if lat else None
    keys = ("requests", "PROHIBITED_CONTENT", "SAFETY", "content_filter")
    print(f"{label:14} codes={dict(codes)} p50={q(.5)}ms p99={q(.99)}ms client_saw={ {k: seen[k] for k in keys} } metric_delta={ {k: int(after[k] - before[k]) for k in keys} }", flush=True)


asyncio.run(main())
```

`qa_stress.sh`

```bash
#!/bin/bash
# run from the synced head tree on the VM. Starts a scripted upstream, base :25931, head :25932 and head second instance :25933 (two workers each)
HEAD=$PWD; BASE=$HOME/w/lit11520-base-fea47279; R=$HEAD/.lit11520; W=$(mktemp -d); PY=$HEAD/.venv/bin/python
export PATH="$HOME/.local/bin:$PATH" LITELLM_MASTER_KEY="sk-$(openssl rand -hex 12)" QA_OUTAGE=$W/outage
for t in $BASE $HEAD; do cmp -s ~/w/lit11520-gates2/litellm/rust_bridge/_rust.abi3.so $t/litellm/rust_bridge/_rust.abi3.so || cp --remove-destination ~/w/lit11520-gates2/litellm/rust_bridge/_rust.abi3.so $t/litellm/rust_bridge/_rust.abi3.so; done
mkdir -p $HEAD/litellm/proxy/_experimental/out/_next; touch $HEAD/litellm/proxy/_experimental/out/index.html
PIDS=()
for p in 25930 25931 25932 25933; do if ss -ltn | grep -q ":$p "; then echo "port $p is taken, stopping"; exit 1; fi; done
stop(){ for p in "${PIDS[@]}"; do kill -- -$p 2>/dev/null; done; sleep 4; for p in "${PIDS[@]}"; do kill -9 -- -$p 2>/dev/null; done; }
trap stop EXIT
(cd $R && exec setsid $PY -m uvicorn qa_up:app --port 25930 --log-level warning) > $W/up.log 2>&1 & PIDS+=($!)
cd $HEAD
PYTHONPATH=$HEAD $PY - > $W/c.yaml <<'P'
import json
from tests.integration._support.vertex import service_account_json
u = "http://127.0.0.1:25930"
ms = [{"model_name": "gem", "litellm_params": {"model": "gemini/gemini-2.5-flash", "api_base": u, "api_key": "scripted"}},
      {"model_name": "vtx", "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "api_base": u, "vertex_project": "scripted", "vertex_location": "us-central1", "vertex_credentials": service_account_json("scripted", u)}}]
print(json.dumps({"model_list": ms, "router_settings": {"num_retries": 0, "disable_cooldowns": True},
  "litellm_settings": {"callbacks": ["prometheus"], "require_auth_for_metrics_endpoint": False, "cache": True, "cache_params": {"type": "local", "mode": "default_off"}},
  "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"}}))
P
start(){ # tree port db
  docker exec lit11520-vmpg psql -U postgres -c "create database $3" >/dev/null 2>&1
  ( cd $1; export PATH="$1/.venv/bin:$PATH" PYTHONPATH="$1:$1/litellm/enterprise" DATABASE_URL="postgresql://postgres@127.0.0.1:25520/$3" LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_SALT_KEY=salt-local PROMETHEUS_MULTIPROC_DIR=$(mktemp -d)
    exec setsid python litellm/proxy/proxy_cli.py --config $W/c.yaml --host 127.0.0.1 --port $2 --num_workers 2 ) > $W/$2.log 2>&1 & PIDS+=($!); }
ready(){ for i in $(seq 90); do curl -sf -m 3 http://127.0.0.1:$1/health/readiness >/dev/null && return; sleep 2; done; echo "NOT READY $1"; tail -20 $W/$1.log; exit 1; }
start $BASE 25931 qasb; start $HEAD 25932 qash; ready 25931; ready 25932
for p in 25931 25932; do grep -q 'Address already in use' $W/$p.log && { echo "$p not ours"; exit 1; }; [ "$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $LITELLM_MASTER_KEY" http://127.0.0.1:$p/v1/models)" = 200 ] || { echo "$p rejects our key"; exit 1; }; done
echo "base $(md5sum < $BASE/litellm/integrations/prometheus.py)"; echo "head $(md5sum < $HEAD/litellm/integrations/prometheus.py)"
F(){ curl -sL http://127.0.0.1:$1/metrics | grep '^litellm_provider_filtered_responses_total' || echo '(no such series)'; }
echo "== short scripted cases, gemini and vertex_ai"
for p in 25931 25932; do echo "-- port $p"; for m in gem vtx; do for k in prompt-blocked candidate-flagged unknown-reason answered; do
  printf '%s %s ' $m $k; curl -s http://127.0.0.1:$p/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"$k\"}]}" | grep -oE '"(finish_reason|native_finish_reason|block_reason)":"[^"]*"' | paste -sd' ' -; done; done; sleep 6; F $p; done
echo "== cache: identical request 8 times with caching on (local cache, one per worker)"
for p in 25931 25932; do echo "-- port $p"; for k in answered candidate-flagged; do echo "$k: distinct response ids over 8 identical requests: $(for i in $(seq 8); do curl -s http://127.0.0.1:$p/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d "{\"model\":\"gem\",\"cache\":{\"use-cache\":true},\"messages\":[{\"role\":\"user\",\"content\":\"$k cached\"}]}" | grep -oE '"id":"[^"]*"'; sleep 0.5; done | sort -u | wc -l)"; done; sleep 6; F $p; done
L(){ $PY $R/qa_load.py "$@"; }
both(){ L "$1 base" $2 $3 http://127.0.0.1:25931 & a=$!; L "$1 head" $2 $3 http://127.0.0.1:25932 & b=$!; }
echo "== warmup"; both warm 10 10; wait $a $b
echo "== steady 20 rps for 130 s, both legs at once"; both steady 20 130; wait $a $b
echo "== spike 120 rps for 15 s"; both spike 120 15; wait $a $b
echo "== after spike 20 rps for 15 s"; both after 20 15; wait $a $b
echo "== chaos 20 rps for 45 s, one worker killed at 10 s, upstream 503 from 25 s to 30 s"
both chaos 20 45; sleep 10
for p in 25931 25932; do w=$(ss -ltnp | grep "127.0.0.1:$p " | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -n | tail -1); grep -qz "QA_OUTAGE=$QA_OUTAGE" /proc/$w/environ && { echo "kill -9 worker $w of port $p"; kill -9 $w; } || echo "worker $w is not ours"; done
sleep 15; touch $QA_OUTAGE; sleep 5; rm -f $QA_OUTAGE; wait $a $b
both recovered 20 15; wait $a $b
echo "== scale: second head instance on the same database, requests alternate"
start $HEAD 25933 qash; ready 25933
L "two-inst head" 20 20 http://127.0.0.1:25932,http://127.0.0.1:25933
for p in 25932 25933; do echo "-- port $p"; F $p; done
echo "== log errors naming the metric or prometheus"
for p in 25931 25932 25933; do echo "$p $(grep -ciE 'prometheus.*(error|exception)|Traceback.*prometheus' $W/$p.log)"; done
echo "== done"
```

`qa_spike.sh`

```bash
#!/bin/bash
# run from the synced head tree on the VM. Starts a scripted upstream, base :25931, head :25932 and head second instance :25933 (two workers each)
HEAD=$PWD; BASE=$HOME/w/lit11520-base-fea47279; R=$HEAD/.lit11520; W=$(mktemp -d); PY=$HEAD/.venv/bin/python
export PATH="$HOME/.local/bin:$PATH" LITELLM_MASTER_KEY="sk-$(openssl rand -hex 12)" QA_OUTAGE=$W/outage
for t in $BASE $HEAD; do cmp -s ~/w/lit11520-gates2/litellm/rust_bridge/_rust.abi3.so $t/litellm/rust_bridge/_rust.abi3.so || cp --remove-destination ~/w/lit11520-gates2/litellm/rust_bridge/_rust.abi3.so $t/litellm/rust_bridge/_rust.abi3.so; done
mkdir -p $HEAD/litellm/proxy/_experimental/out/_next; touch $HEAD/litellm/proxy/_experimental/out/index.html
PIDS=()
for p in 25930 25931 25932 25933; do if ss -ltn | grep -q ":$p "; then echo "port $p is taken, stopping"; exit 1; fi; done
stop(){ for p in "${PIDS[@]}"; do kill -- -$p 2>/dev/null; done; sleep 4; for p in "${PIDS[@]}"; do kill -9 -- -$p 2>/dev/null; done; }
trap stop EXIT
(cd $R && exec setsid $PY -m uvicorn qa_up:app --port 25930 --log-level warning) > $W/up.log 2>&1 & PIDS+=($!)
cd $HEAD
PYTHONPATH=$HEAD $PY - > $W/c.yaml <<'P'
import json
from tests.integration._support.vertex import service_account_json
u = "http://127.0.0.1:25930"
ms = [{"model_name": "gem", "litellm_params": {"model": "gemini/gemini-2.5-flash", "api_base": u, "api_key": "scripted"}},
      {"model_name": "vtx", "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "api_base": u, "vertex_project": "scripted", "vertex_location": "us-central1", "vertex_credentials": service_account_json("scripted", u)}}]
print(json.dumps({"model_list": ms, "router_settings": {"num_retries": 0, "disable_cooldowns": True},
  "litellm_settings": {"callbacks": ["prometheus"], "require_auth_for_metrics_endpoint": False, "cache": True, "cache_params": {"type": "local", "mode": "default_off"}},
  "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"}}))
P
start(){ # tree port db
  docker exec lit11520-vmpg psql -U postgres -c "create database $3" >/dev/null 2>&1
  ( cd $1; export PATH="$1/.venv/bin:$PATH" PYTHONPATH="$1:$1/litellm/enterprise" DATABASE_URL="postgresql://postgres@127.0.0.1:25520/$3" LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_SALT_KEY=salt-local PROMETHEUS_MULTIPROC_DIR=$(mktemp -d)
    exec setsid python litellm/proxy/proxy_cli.py --config $W/c.yaml --host 127.0.0.1 --port $2 --num_workers 2 ) > $W/$2.log 2>&1 & PIDS+=($!); }
ready(){ for i in $(seq 90); do curl -sf -m 3 http://127.0.0.1:$1/health/readiness >/dev/null && return; sleep 2; done; echo "NOT READY $1"; tail -20 $W/$1.log; exit 1; }
start $HEAD 25932 qash; sleep 8; start $BASE 25931 qasb; ready 25931; ready 25932
for p in 25931 25932; do grep -q 'Address already in use' $W/$p.log && { echo "$p not ours"; exit 1; }; [ "$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $LITELLM_MASTER_KEY" http://127.0.0.1:$p/v1/models)" = 200 ] || { echo "$p rejects our key"; exit 1; }; done
echo "base $(md5sum < $BASE/litellm/integrations/prometheus.py)"; echo "head $(md5sum < $HEAD/litellm/integrations/prometheus.py)"
L(){ $PY $R/qa_load.py "$@"; }
both(){ L "$1 head" $2 $3 http://127.0.0.1:25932 & b=$!; L "$1 base" $2 $3 http://127.0.0.1:25931 & a=$!; }
both warm 10 10; wait $a $b
for n in 1 2 3 4 5; do both spike$n 120 15; wait $a $b; sleep 12
for p in 25931 25932; do echo "$p logging-worker timeouts since start, per worker: $(grep -oE '[0-9]+ timed out since start' $W/$p.log | tail -3 | paste -sd' ' -)"; done; done
echo "== done"
```
