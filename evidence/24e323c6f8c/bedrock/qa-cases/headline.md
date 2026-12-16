### QA headline: Bedrock, OTEL_IGNORE_CONTEXT_PROPAGATION in config.yaml

Before e5256ac4abb, after 24e323c6f8c, OTel v2, flag only in `environment_variables`, real Bedrock us-west-2.
Lines: what Bedrock received (recording HTTPS proxy), verbatim.

```bash
P=http://127.0.0.1:17540   # before: :17510
M=us.anthropic.claude-haiku-4-5-20251001-v1:0   # deployments bedrock-haiku and $M, both bedrock/$M
U=end-user-$(uuidgen)
H=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "tracestate: vendor=caller"
   -H "traceparent: 00-$(openssl rand -hex 16)-00f067aa0ba902b7-01" -H "baggage: session.id=sess-$(uuidgen),user.id=user-from-caller")
```

**1. /v1/chat/completions**
```bash
curl -sS -D- $P/v1/chat/completions "${H[@]}" -d '{"model":"bedrock-haiku","max_tokens":16,"user":"'$U'","messages":[{"role":"user","content":"hi"}]}'
```
- before: `traceparent: (none) | tracestate: (none) | baggage: (none)`
  - 200/Bedrock 200; server span under the caller's span (+ Bedrock span); session_id: baggage session.id; Mixpanel user.id: baggage user.id
- after: `traceparent: (none) | tracestate: (none) | baggage: (none)`
  - 200/Bedrock 200; server span new root (+ Bedrock span); session_id: caller's trace ID; Mixpanel user.id: end user

**2. /v1/messages**
```bash
curl -sS -D- $P/v1/messages "${H[@]}" -H "anthropic-version: 2023-06-01" -d '{"model":"bedrock-haiku","max_tokens":16,"litellm_metadata":{"user":"'$U'"},"messages":[{"role":"user","content":"hi"}]}'
```
- before: `traceparent: (none) | tracestate: (none) | baggage: (none)`
  - 200/Bedrock 200; server span under the caller's span (+ Bedrock span); session_id: baggage session.id; Mixpanel user.id: baggage user.id
- after: `traceparent: (none) | tracestate: (none) | baggage: (none)`
  - 200/Bedrock 200; server span new root (+ Bedrock span); session_id: caller's trace ID; Mixpanel user.id: end user

**3. chat with forward_traceparent_to_llm_provider**
```yaml
litellm_settings:
  forward_traceparent_to_llm_provider: true
```
(same curl as 1)
- before: `traceparent: 00-d41f1f1461984cb68e3b95d4d0dbed5a-00f067aa0ba902b7-01 | tracestate: (none) | baggage: (none)` (caller's, verbatim)
  - 200/Bedrock 200; server span under the caller's span (+ Bedrock span); session_id: baggage session.id; Mixpanel user.id: baggage user.id
- after: `traceparent: 00-f185dce6fec140b8aa02c609846a396a-00f067aa0ba902b7-01 | tracestate: (none) | baggage: (none)` (caller's, verbatim)
  - 200/Bedrock 200; server span new root (+ Bedrock span); session_id: caller's trace ID; Mixpanel user.id: end user

**4. /bedrock/model/$M/converse pass-through**
```bash
curl -sS -D- $P/bedrock/model/$M/converse "${H[@]}" -H "x-litellm-customer-id: $U" -d '{"messages":[{"role":"user","content":[{"text":"hi"}]}],"inferenceConfig":{"maxTokens":16}}'
```
- before: `traceparent: (none) | tracestate: (none) | baggage: (none)`
  - 200/Bedrock 200; server span under the caller's span (+ Bedrock span); session_id: baggage session.id; Mixpanel user.id: baggage user.id
- after: `traceparent: (none) | tracestate: (none) | baggage: (none)`
  - 200/Bedrock 200; server span new root (+ Bedrock span); session_id: caller's trace ID; Mixpanel user.id: end user

**5. Bedrock agent runtime relay**
```bash
curl -sS -D- $P/bedrock/agents/AAAAAAAAAA/agentAliases/TSTALIASID/sessions/s1/text "${H[@]}" -H "x-litellm-customer-id: $U" -d '{"inputText":"hi"}'
```
- before: `traceparent: 00-409f7d6deccd4d20b5b7d82e81eddf59-6b1f91e7046439b1-01 | tracestate: vendor=caller | baggage: session.id=sess-fa8d8609-2630-4c60-8517-583b3757d0d6,user.id=user-from-caller` (caller's trace, proxy span)
  - 404/Bedrock 404; server span under the caller's span; session_id: other; no Mixpanel span
- after: `traceparent: 00-7190cf209125b7eb0fc07a9e8226bd99-4a8e3a123f3d45f4-03 | tracestate: (none) | baggage: (none)` (proxy's trace, = `traceresponse`)
  - 404/Bedrock 404; server span new root; session_id: other; no Mixpanel span
