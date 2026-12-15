"""headline8.py <cases dir>: writes <cases dir>/headline.md from the b-cfg (before) and a-cfg (after) records: per headline
case the curl, the config fragment and the raw trace headers (or SDK span trace ID) seen upstream, verbatim."""

import json
import sys

D = sys.argv[1]
BEFORE, AFTER = "b-cfg", "a-cfg"
PORTS = {"b-cfg": 16510, "a-cfg": 16540}


def load(leg: str) -> dict:
    return {json.loads(line)["cell"]: json.loads(line) for line in open(f"{D}/{leg}-observed.jsonl")}


b, a = load(BEFORE), load(AFTER)


def lines(o: dict) -> str:
    def one(name: str, vals: list) -> str:
        return f"{name}: {', '.join(vals) if vals else '(none)'}"

    if not o.get("raw_traceparent"):
        return "(no upstream request)"
    return " | ".join((one("traceparent", o["raw_traceparent"][0]), one("tracestate", o["raw_tracestate"][0]), one("baggage", o["raw_baggage"][0])))


def spans(o: dict) -> str:
    got = o.get("sdk_spans") or []
    if not got:
        return "(no tools/call span found)"
    return "; ".join(
        f"`{s['span']}` trace `{s['trace_id'].rjust(32, '0')}` parent `{s['parent']}` ({s['trace_is']}; trace root: {', '.join(s['trace_roots'])})"
        for s in got
    )


CASES = [
    ("Forward relay", "relay_forward", "- path: /relay/forward\n  forward_headers: true",
     'curl -sS $P/relay/forward "${H[@]}" -d "$CHAT"'),
    ("Equal-value configured route", "eq_fwd",
     "- path: /relay/eq\n  forward_headers: true    # /relay/eq-plain: false, same result\n  headers:\n    traceparent: \"00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01\"\n    tracestate: \"vendor=caller\"\n    baggage: \"route.eq=qa-equal-baggage\"",
     'curl -sS $P/relay/eq "${HE[@]}" -d "$CHAT"'),
    ("Preserve route", "relay_preserve", "- path: /relay/preserve\n  forward_headers: true\n  preserve_trace_context: true",
     'curl -sS $P/relay/preserve "${H[@]}" -d "$CHAT"'),
    ("Plugin proxy", "plugin", "plugins:\n  - name: qa-plugin\n    url: \"http://127.0.0.1:<recorder>/p\"",
     'curl -sS $P/plugin-proxy/qa-plugin/echo "${H[@]}" -d \'{"note":"qa<mark>"}\''),
    ("/anthropic", "anthropic", "ANTHROPIC_API_BASE=http://127.0.0.1:<recorder>/a  # dummy key, upstream 401",
     'curl -sS $P/anthropic/v1/messages "${H[@]}" -H "anthropic-version: 2023-06-01" -d \'{"model":"claude-haiku-4-5","max_tokens":8,"messages":[{"role":"user","content":"qa<mark>"}]}\''),
    ("MCP server extra_headers", "mcp_xh", "mcp_servers:\n  qa_math_xh:\n    extra_headers: [\"traceparent\", \"baggage\"]",
     'curl -sS $P/mcp "${H[@]}" "${M[@]}" -H "MCP-Session-Id: $SID" -d "$(call qa_math_xh-add \'{"a":1,"b":1}\')"'),
    ("Admin MCP SDK span", "admin_mcp", "LITELLM_ENABLE_ADMIN_MCP=true  # /admin/mcp",
     'curl -sS $P/admin/mcp "${H[@]}" "${M[@]}" -d "$(call list_keys \'{}\')"'),
]

out = [
    "### QA headline: relay trace context with OTEL_IGNORE_CONTEXT_PROPAGATION set in config.yaml",
    "",
    f"Before e5256ac4abb (:{PORTS[BEFORE]}), after fff09c31f6f (:{PORTS[AFTER]}), `LITELLM_OTEL_V2=true`, flag only in",
    "`environment_variables`. Lines: what the upstream recorder saw, verbatim; spans: the SDK `tools/call` span in Jaeger.",
    "",
    "```bash",
    "P=http://127.0.0.1:16540   # before: :16510",
    "TP=00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01",
    "TPE=00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01",
    'H=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "traceparent: $TP"',
    '   -H "tracestate: vendor=caller" -H "baggage: user.id=user-from-caller,session.id=qa-caller-session")',
    'HE=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "traceparent: $TPE"',
    '    -H "tracestate: vendor=caller" -H "baggage: route.eq=qa-equal-baggage")',
    'M=(-H "Accept: application/json, text/event-stream" -H "MCP-Protocol-Version: 2025-11-25")',
    "CHAT='{\"model\":\"gpt-5.4-nano\",\"max_completion_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"qa<mark>\"}]}'",
    "# MCP: initialize + notifications/initialized first (/mcp returns MCP-Session-Id as SID; /admin/mcp is stateless)",
    "META=00-$(openssl rand -hex 16)-2222222222222222-01   # _meta traceparent, span ID 2222222222222222",
    "call() { printf '{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"%s\",\"arguments\":%s,\"_meta\":{\"traceparent\":\"%s\"}}}' \"$1\" \"$2\" \"$META\"; }",
    "```",
]
for i, (title, cell, cfg, curl) in enumerate(CASES, 1):
    bo, ao = b[cell], a[cell]
    out += ["", f"**{i}. {title}**", "```yaml", cfg, "```", "```bash", curl, "```"]
    if cell == "admin_mcp":
        out += [f"- `_meta` before: `{bo['meta_tp']}` after: `{ao['meta_tp']}`", f"- before: {spans(bo)}", f"- after: {spans(ao)}"]
    else:
        out += [f"- before: `{lines(bo)}`", f"- after: `{lines(ao)}`"]
        if cell == "mcp_xh":
            out += [f"- SDK span before: {spans(bo)}", f"- SDK span after: {spans(ao)}"]
        if ao.get("traceresponse") and cell in ("relay_forward", "anthropic", "mcp_xh"):
            out += [f"- after `traceresponse`: `{ao['traceresponse']}`"]
text = "\n".join(out) + "\n"
open(f"{D}/headline.md", "w").write(text)
print(len(text), "chars")
