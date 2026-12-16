### QA headline: relay trace context with OTEL_IGNORE_CONTEXT_PROPAGATION set in config.yaml

Before e5256ac4abb, after 24e323c6f8c, `LITELLM_OTEL_V2=true`, flag only in `environment_variables`.
Lines: what the upstream saw, verbatim; spans: the SDK `tools/call` span in Jaeger.

```bash
P=http://127.0.0.1:17340   # before: :17310
TP=00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01
TPE=00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01
A=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json")
C=(-H "tracestate: vendor=caller" -H "baggage: user.id=user-from-caller,session.id=qa-caller-session")
H=("${A[@]}" -H "traceparent: $TP" "${C[@]}")
HE=("${A[@]}" -H "traceparent: $TPE" -H "tracestate: vendor=caller" -H "baggage: route.eq=qa-equal-baggage")
M=(-H "Accept: application/json, text/event-stream" -H "MCP-Protocol-Version: 2025-11-25")
CHAT='{"model":"gpt-5.4-nano","max_completion_tokens":16,"messages":[{"role":"user","content":"qa<mark>"}]}'
# MCP: initialize + notifications/initialized first; SID from /mcp's MCP-Session-Id
META=00-$(openssl rand -hex 16)-2222222222222222-01   # _meta traceparent
call() { printf '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"%s","arguments":%s,"_meta":{"traceparent":"%s"}}}' "$1" "$2" "$META"; }
```

**1. Forward relay**
```yaml
- path: /relay/forward
  forward_headers: true
```
```bash
curl -sS $P/relay/forward "${H[@]}" -d "$CHAT"
```
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-49d773c82d4738d7-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: 00-ff525325526636ff4f2ac1b4f116af30-1fbcac90bed5ac3e-03 | tracestate: (none) | baggage: (none)` (= its `traceresponse`)

**2. Equal-value configured route**
```yaml
- path: /relay/eq
  forward_headers: true    # /relay/eq-plain: false, same result
  headers:
    traceparent: "00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01"
    tracestate: "vendor=caller"
    baggage: "route.eq=qa-equal-baggage"
```
```bash
curl -sS $P/relay/eq "${HE[@]}" -d "$CHAT"
```
- before: `traceparent: 00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-f05e4168d0512c08-01 | tracestate: vendor=caller | baggage: route.eq=qa-equal-baggage`
- after: `traceparent: 00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01 | tracestate: vendor=caller | baggage: route.eq=qa-equal-baggage`

**3. Preserve route**
```yaml
- path: /relay/preserve
  forward_headers: true
  preserve_trace_context: true
```
```bash
curl -sS $P/relay/preserve "${H[@]}" -d "$CHAT"
```
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01 | tracestate: vendor=caller | baggage: (none)`

**4. Plugin proxy**
```yaml
plugins:
  - name: qa-plugin
    url: "http://127.0.0.1:<recorder>/p"
```
```bash
curl -sS -D- $P/plugin-proxy/qa-plugin/echo "${H[@]}" -d '{"note":"qa<mark>"}'
curl -sS -D- $P/plugin-proxy/qa-plugin/echo "${A[@]}" "${C[@]}" -d '{"note":"qa<mark>"}'
```
- `$TP`, before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- `$TP`, after: `traceparent: 00-b46248ca651fdbaefe83438d984a0ebf-4a2ff6632c983208-03 | tracestate: (none) | baggage: (none)` (= its `traceresponse`, the root `POST /plugin-proxy/{plugin_name}/{path:path}` span in Jaeger)
- no traceparent, before: `traceparent: (none) | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- no traceparent, after: `traceparent: (none) | tracestate: (none) | baggage: (none)`

**5. /anthropic**
```yaml
ANTHROPIC_API_BASE=http://127.0.0.1:<recorder>/a  # dummy key, upstream 401
```
```bash
curl -sS $P/anthropic/v1/messages "${H[@]}" -H "anthropic-version: 2023-06-01" -d '{"model":"claude-haiku-4-5","max_tokens":8,"messages":[{"role":"user","content":"qa<mark>"}]}'
```
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-d3255b130f75f291-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: 00-8fa72887c94c6152cc093ca728884db5-27fdd203e8d1e685-03 | tracestate: (none) | baggage: (none)` (= its `traceresponse`)

**6. MCP server extra_headers**
```yaml
mcp_servers:
  qa_math_xh:
    extra_headers: ["traceparent", "baggage"]
```
```bash
curl -sS $P/mcp "${H[@]}" "${M[@]}" -H "MCP-Session-Id: $SID" -d "$(call qa_math_xh-add '{"a":1,"b":1}')"
```
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-a5fe7d2f35ac9605-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01 | tracestate: (none) | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- SDK span before: `tools/call qa_math_xh-add` trace `46c723d5b50a4b52b1a81d4a0f76be64`, parent `2222222222222222` (the `_meta` trace)
- SDK span after: `tools/call qa_math_xh-add` trace `0e873099dcfc0b1985628868e51cdcbc`, parent `9f484f80b789479d` (proxy trace, root `POST /mcp`)

**7. Admin MCP SDK span**
```yaml
LITELLM_ENABLE_ADMIN_MCP=true  # /admin/mcp
```
```bash
curl -sS $P/admin/mcp "${H[@]}" "${M[@]}" -d "$(call list_keys '{}')"
```
- before: `tools/call list_keys` trace `91f2cef203194ad98919f576a3239e0f`, parent `2222222222222222` (the `_meta` trace)
- after: `tools/call list_keys` trace `9e182ab5dcff474ca5673771dac496ef`, parent `4b5c9e575e5c4391` (proxy trace, root `POST /admin`)
