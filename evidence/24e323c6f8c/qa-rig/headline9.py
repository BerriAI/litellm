"""headline9.py <cases dir>: writes <cases dir>/headline.md from the b-cfg (before) and a-cfg (after) records: per headline
case the curl, the config fragment and the raw trace headers (or SDK span trace ID) seen upstream, verbatim. Case 4
(/plugin-proxy) has two variants: with a caller traceparent and without one (the malformed-traceparent cell stays in
table.md, to keep headline.md under 6000 characters)."""

import json
import sys

D = sys.argv[1]
BEFORE, AFTER = "b-cfg", "a-cfg"
PORTS = {"b-cfg": 17310, "a-cfg": 17340}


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

    def one(s: dict) -> str:
        where = "the `_meta` trace" if s["trace_is"] == "_meta trace" else f"{s['trace_is']}, root `{s['trace_roots'][0]}`"
        return f"`{s['span']}` trace `{s['trace_id'].rjust(32, '0')}`, parent `{s['parent']}` ({where})"

    return "; ".join(one(s) for s in got)


def tr_note(o: dict) -> str:
    """" (= its traceresponse ...)" when the upstream traceparent is the response's own traceresponse, verbatim."""
    tps = (o.get("raw_traceparent") or [[]])[0]
    if not tps or tps[0] != o.get("traceresponse"):
        return ""
    got = [x for x in o.get("upstream_tp_span") or [] if x.get("found")]
    where = f", the {'root ' if not got[0].get('parent') else ''}`{got[0]['operation']}` span in Jaeger" if got else ""
    return f" (= its `traceresponse`{where})"


PLUGIN_CFG = "plugins:\n  - name: qa-plugin\n    url: \"http://127.0.0.1:<recorder>/p\""
CASES = [
    ("Forward relay", "relay_forward", "- path: /relay/forward\n  forward_headers: true",
     'curl -sS $P/relay/forward "${H[@]}" -d "$CHAT"'),
    ("Equal-value configured route", "eq_fwd",
     "- path: /relay/eq\n  forward_headers: true    # /relay/eq-plain: false, same result\n  headers:\n    traceparent: \"00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01\"\n    tracestate: \"vendor=caller\"\n    baggage: \"route.eq=qa-equal-baggage\"",
     'curl -sS $P/relay/eq "${HE[@]}" -d "$CHAT"'),
    ("Preserve route", "relay_preserve", "- path: /relay/preserve\n  forward_headers: true\n  preserve_trace_context: true",
     'curl -sS $P/relay/preserve "${H[@]}" -d "$CHAT"'),
    ("Plugin proxy", "plugin", PLUGIN_CFG, None),
    ("/anthropic", "anthropic", "ANTHROPIC_API_BASE=http://127.0.0.1:<recorder>/a  # dummy key, upstream 401",
     'curl -sS $P/anthropic/v1/messages "${H[@]}" -H "anthropic-version: 2023-06-01" -d \'{"model":"claude-haiku-4-5","max_tokens":8,"messages":[{"role":"user","content":"qa<mark>"}]}\''),
    ("MCP server extra_headers", "mcp_xh", "mcp_servers:\n  qa_math_xh:\n    extra_headers: [\"traceparent\", \"baggage\"]",
     'curl -sS $P/mcp "${H[@]}" "${M[@]}" -H "MCP-Session-Id: $SID" -d "$(call qa_math_xh-add \'{"a":1,"b":1}\')"'),
    ("Admin MCP SDK span", "admin_mcp", "LITELLM_ENABLE_ADMIN_MCP=true  # /admin/mcp",
     'curl -sS $P/admin/mcp "${H[@]}" "${M[@]}" -d "$(call list_keys \'{}\')"'),
]
PLUGIN_VARIANTS = [
    ("plugin", "`$TP`", 'curl -sS -D- $P/plugin-proxy/qa-plugin/echo "${H[@]}" -d \'{"note":"qa<mark>"}\''),
    ("plugin_notp", "no traceparent", 'curl -sS -D- $P/plugin-proxy/qa-plugin/echo "${A[@]}" "${C[@]}" -d \'{"note":"qa<mark>"}\''),
]

out = [
    "### QA headline: relay trace context with OTEL_IGNORE_CONTEXT_PROPAGATION set in config.yaml",
    "",
    f"Before e5256ac4abb, after 24e323c6f8c, `LITELLM_OTEL_V2=true`, flag only in `environment_variables`.",
    "Lines: what the upstream saw, verbatim; spans: the SDK `tools/call` span in Jaeger.",
    "",
    "```bash",
    "P=http://127.0.0.1:17340   # before: :17310",
    "TP=00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01",
    "TPE=00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01",
    'A=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json")',
    'C=(-H "tracestate: vendor=caller" -H "baggage: user.id=user-from-caller,session.id=qa-caller-session")',
    'H=("${A[@]}" -H "traceparent: $TP" "${C[@]}")',
    'HE=("${A[@]}" -H "traceparent: $TPE" -H "tracestate: vendor=caller" -H "baggage: route.eq=qa-equal-baggage")',
    'M=(-H "Accept: application/json, text/event-stream" -H "MCP-Protocol-Version: 2025-11-25")',
    "CHAT='{\"model\":\"gpt-5.4-nano\",\"max_completion_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"qa<mark>\"}]}'",
    "# MCP: initialize + notifications/initialized first; SID from /mcp's MCP-Session-Id",
    "META=00-$(openssl rand -hex 16)-2222222222222222-01   # _meta traceparent",
    "call() { printf '{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"%s\",\"arguments\":%s,\"_meta\":{\"traceparent\":\"%s\"}}}' \"$1\" \"$2\" \"$META\"; }",
    "```",
]
for i, (title, cell, cfg, curl) in enumerate(CASES, 1):
    if cell == "plugin":
        out += ["", f"**{i}. {title}**", "```yaml", cfg, "```", "```bash"] + [c for _, _, c in PLUGIN_VARIANTS] + ["```"]
        for vcell, label, _ in PLUGIN_VARIANTS:
            bo, ao = b[vcell], a[vcell]
            out += [f"- {label}, before: `{lines(bo)}`", f"- {label}, after: `{lines(ao)}`{tr_note(ao)}"]
        continue
    bo, ao = b[cell], a[cell]
    out += ["", f"**{i}. {title}**", "```yaml", cfg, "```", "```bash", curl, "```"]
    if cell == "admin_mcp":
        out += [f"- before: {spans(bo)}", f"- after: {spans(ao)}"]
    else:
        out += [f"- before: `{lines(bo)}`", f"- after: `{lines(ao)}`{tr_note(ao)}"]
        if cell == "mcp_xh":
            out += [f"- SDK span before: {spans(bo)}", f"- SDK span after: {spans(ao)}"]
text = "\n".join(out) + "\n"
open(f"{D}/headline.md", "w").write(text)
print(len(text), "chars")
