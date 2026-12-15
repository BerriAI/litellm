### QA headline: relay trace context with OTEL_IGNORE_CONTEXT_PROPAGATION set in config.yaml

Before e5256ac4abb (:16510), after fff09c31f6f (:16540), `LITELLM_OTEL_V2=true`, flag only in
`environment_variables`. Lines: what the upstream recorder saw, verbatim; spans: the SDK `tools/call` span in Jaeger.

```bash
P=http://127.0.0.1:16540   # before: :16510
TP=00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01
TPE=00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01
H=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "traceparent: $TP"
   -H "tracestate: vendor=caller" -H "baggage: user.id=user-from-caller,session.id=qa-caller-session")
HE=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "traceparent: $TPE"
    -H "tracestate: vendor=caller" -H "baggage: route.eq=qa-equal-baggage")
M=(-H "Accept: application/json, text/event-stream" -H "MCP-Protocol-Version: 2025-11-25")
CHAT='{"model":"gpt-5.4-nano","max_completion_tokens":16,"messages":[{"role":"user","content":"qa<mark>"}]}'
# MCP: initialize + notifications/initialized first (/mcp returns MCP-Session-Id as SID; /admin/mcp is stateless)
META=00-$(openssl rand -hex 16)-2222222222222222-01   # _meta traceparent, span ID 2222222222222222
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
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-307db16f4f2825c4-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: 00-40bf5149882a64a437485b9d40c89141-1b3d28332e315328-03 | tracestate: (none) | baggage: (none)`
- after `traceresponse`: `00-40bf5149882a64a437485b9d40c89141-1b3d28332e315328-03`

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
- before: `traceparent: 00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-458230d52f2fdb93-01 | tracestate: vendor=caller | baggage: route.eq=qa-equal-baggage`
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
curl -sS $P/plugin-proxy/qa-plugin/echo "${H[@]}" -d '{"note":"qa<mark>"}'
```
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: (none) | tracestate: (none) | baggage: (none)`

**5. /anthropic**
```yaml
ANTHROPIC_API_BASE=http://127.0.0.1:<recorder>/a  # dummy key, upstream 401
```
```bash
curl -sS $P/anthropic/v1/messages "${H[@]}" -H "anthropic-version: 2023-06-01" -d '{"model":"claude-haiku-4-5","max_tokens":8,"messages":[{"role":"user","content":"qa<mark>"}]}'
```
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-57145408acff5e27-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: 00-0a3e6abb96657280a889faabe0692d6f-3080e6215b09482d-03 | tracestate: (none) | baggage: (none)`
- after `traceresponse`: `00-0a3e6abb96657280a889faabe0692d6f-3080e6215b09482d-03`

**6. MCP server extra_headers**
```yaml
mcp_servers:
  qa_math_xh:
    extra_headers: ["traceparent", "baggage"]
```
```bash
curl -sS $P/mcp "${H[@]}" "${M[@]}" -H "MCP-Session-Id: $SID" -d "$(call qa_math_xh-add '{"a":1,"b":1}')"
```
- before: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-5d6da399046836ec-01 | tracestate: vendor=caller | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- after: `traceparent: 00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01 | tracestate: (none) | baggage: user.id=user-from-caller,session.id=qa-caller-session`
- SDK span before: `tools/call qa_math_xh-add` trace `633a952b5b784eaeb54cd0b3dea2e7e4` parent `2222222222222222` (_meta trace; trace root: tools/call qa_math_xh-add (parent 2222222222222222 not in trace))
- SDK span after: `tools/call qa_math_xh-add` trace `2c04bb17425ab1d7f21c4592b81a3ff9` parent `fe809b6d725d9b9e` (proxy trace; trace root: POST /mcp)
- after `traceresponse`: `00-2c04bb17425ab1d7f21c4592b81a3ff9-fe809b6d725d9b9e-03`

**7. Admin MCP SDK span**
```yaml
LITELLM_ENABLE_ADMIN_MCP=true  # /admin/mcp
```
```bash
curl -sS $P/admin/mcp "${H[@]}" "${M[@]}" -d "$(call list_keys '{}')"
```
- `_meta` before: `00-6dfd572482d24dedb5833f7bbcdc9d90-2222222222222222-01` after: `00-06618ff678ec4cc994396c35d172b157-2222222222222222-01`
- before: `tools/call list_keys` trace `6dfd572482d24dedb5833f7bbcdc9d90` parent `2222222222222222` (_meta trace; trace root: tools/call list_keys (parent 2222222222222222 not in trace))
- after: `tools/call list_keys` trace `074a6fc1965b6459cfbc4bb99d57387b` parent `168be93c56a8fe76` (proxy trace; trace root: POST /admin)
